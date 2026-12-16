#include "../SuppressLLVMWarnings.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <optional>
#include <string>
#include <system_error>
#include <utility>

using namespace llvm;

// Clone OldFn into NewFn, remapping its arguments to RebuiltArgs.
// Each arg of OldFn is replaced with the corresponding value in RebuiltArgs.
// For scalars, RebuiltArgs contains the value cast and/or truncated to the
// original type.
extern "C" void LLVMRustOffloadMapper(LLVMValueRef OldFn, LLVMValueRef NewFn,
                                      const LLVMValueRef *RebuiltArgs) {
  llvm::Function *oldFn = llvm::unwrap<llvm::Function>(OldFn);
  llvm::Function *newFn = llvm::unwrap<llvm::Function>(NewFn);

  // Map old arguments to new arguments. We skip the first dyn_ptr argument,
  // since it can't be used directly by user code.
  llvm::ValueToValueMapTy vmap;
  auto newArgIt = newFn->arg_begin();
  newArgIt->setName("dyn_ptr");

  unsigned i = 0;
  for (auto &oldArg : oldFn->args()) {
    vmap[&oldArg] = unwrap<Value>(RebuiltArgs[i++]);
  }

  llvm::SmallVector<llvm::ReturnInst *, 8> returns;
  llvm::CloneFunctionInto(newFn, oldFn, vmap,
                          llvm::CloneFunctionChangeType::LocalChangesOnly,
                          returns);

  BasicBlock &entry = newFn->getEntryBlock();
  BasicBlock &clonedEntry = *std::next(newFn->begin());

  if (entry.getTerminator())
    entry.getTerminator()->eraseFromParent();

  IRBuilder<> B(&entry);
  B.CreateBr(&clonedEntry);
}

static bool hasOffloadEntries(Module &M) {
  for (GlobalVariable &GV : M.globals())
    if (GV.hasSection() && GV.getSection() == "llvm_offload_entries")
      return true;
  return false;
}

static bool reportAndFailOffload(Error E, const char *What) {
  handleAllErrors(std::move(E), [&](const ErrorInfoBase &EI) {
    errs() << "rust offload backend: " << What << ": " << EI.message() << "\n";
  });
  return false;
}

/// Returns the target architecture (e.g. "sm_86") named by the `.target`
/// directive of the given PTX text. The result points into `PtxBuf`.
static Expected<StringRef> getPtxArch(MemoryBufferRef PtxBuf) {
  const Regex TargetRe("^\\.target[[:space:]]+([^,[:space:]]+)",
                       Regex::Newline);

  SmallVector<StringRef, 2> M;
  if (!TargetRe.match(PtxBuf.getBuffer(), &M))
    return createStringError("no .target directive in %s",
                             PtxBuf.getBufferIdentifier().str().c_str());

  return M[1];
}

static Expected<std::unique_ptr<MemoryBuffer>>
assembleWithPtxas(MemoryBufferRef PtxBuf) {
  Expected<StringRef> ArchOrErr = getPtxArch(PtxBuf);
  if (!ArchOrErr)
    return ArchOrErr.takeError();

  const ErrorOr<std::string> Ptxas = sys::findProgramByName("ptxas");
  if (!Ptxas)
    return createStringError(Ptxas.getError(), "ptxas not found in PATH");

  SmallString<128> CubinFilePath;
  if (std::error_code E =
          sys::fs::createTemporaryFile("rust-offload", "cubin", CubinFilePath))
    return errorCodeToError(E);

  auto Cleanup = scope_exit([&] {
    if (std::error_code E = sys::fs::remove(CubinFilePath))
      (void)reportAndFailOffload(errorCodeToError(E),
                                 "assembleWithPtxas: CubinFilePath cleanup");
  });

  const StringRef Args[] = {
      *Ptxas,     "-m64",          "-O3",         "--gpu-name",
      *ArchOrErr, "--output-file", CubinFilePath, PtxBuf.getBufferIdentifier(),
  };

  std::string ErrorMsg;
  const int Status =
      sys::ExecuteAndWait(*Ptxas, Args, std::nullopt, {}, 0, 0, &ErrorMsg);

  if (Status != 0)
    return createStringError("assembleWithPtxas: status %d: %s", Status,
                             ErrorMsg.c_str());

  ErrorOr<std::unique_ptr<MemoryBuffer>> CubinOrError =
      MemoryBuffer::getFileAsStream(CubinFilePath);
  if (!CubinOrError)
    return errorCodeToError(CubinOrError.getError());

  return std::move(*CubinOrError);
}

static Expected<std::unique_ptr<MemoryBuffer>>
loadDeviceImage(const char *DeviceImagePath) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFile(DeviceImagePath);
  if (std::error_code EC = BufOrErr.getError())
    return createFileError(DeviceImagePath, EC);
  std::unique_ptr<MemoryBuffer> Buf = std::move(*BufOrErr);

  std::unique_ptr<MemoryBuffer> DeviceImage;
  StringRef Ext = sys::path::extension(DeviceImagePath);
  if (Ext == ".ptx") {
    Expected<std::unique_ptr<MemoryBuffer>> CubinOrErr =
        assembleWithPtxas(Buf->getMemBufferRef());
    if (!CubinOrErr)
      return CubinOrErr.takeError();
    DeviceImage = std::move(*CubinOrErr);
  } else if (Ext == ".elf") {
    DeviceImage = std::move(Buf);
  } else {
    return createStringError(
        "unsupported device image %s: expected .ptx or .elf", DeviceImagePath);
  }
  return DeviceImage;
}

extern "C" bool LLVMRustOffloadWrapImages(LLVMModuleRef HostMRef,
                                          const char *DeviceImagePath) {
  Module &M = *unwrap(HostMRef);
  if (!hasOffloadEntries(M))
    return true;

  Expected<std::unique_ptr<MemoryBuffer>> DeviceImage =
      loadDeviceImage(DeviceImagePath);

  if (!DeviceImage)
    return reportAndFailOffload(DeviceImage.takeError(), "device image");

  StringRef ImageBuf = (*DeviceImage)->getBuffer();
  ArrayRef<char> Image(ImageBuf.data(), ImageBuf.size());

  if (Error E = offloading::wrapOpenMPBinaries(
          M, {Image}, offloading::getOffloadEntryArray(M), /*Suffix=*/"",
          /*Relocatable=*/
          false))
    return reportAndFailOffload(std::move(E), "wrapOpenMPBinaries");
  return true;
}

extern "C" bool LLVMRustLibOffloadEmbedImage(LLVMModuleRef HostMRef,
                                             const char *DeviceImagePath) {
  Module &M = *unwrap(HostMRef);

  Expected<std::unique_ptr<MemoryBuffer>> DeviceImage =
      loadDeviceImage(DeviceImagePath);

  if (!DeviceImage)
    return reportAndFailOffload(DeviceImage.takeError(), "device image");

  StringRef ImageBuf = (*DeviceImage)->getBuffer();
  ArrayRef<char> Image(ImageBuf.data(), ImageBuf.size());

  LLVMContext &C = M.getContext();

  auto *Data = ConstantDataArray::get(C, Image);
  auto *Img = new GlobalVariable(M, Data->getType(), /*isConstant=*/true,
                                 GlobalVariable::InternalLinkage, Data,
                                 ".rust_offload.device_image");
  Img->setUnnamedAddr(GlobalVariable::UnnamedAddr::Global);

  auto *PtrTy = PointerType::getUnqual(C);
  auto *IntPtrTy = M.getDataLayout().getIntPtrType(C);

  auto *RetTy = StructType::get(C, {PtrTy, IntPtrTy});

  auto *FuncTy = FunctionType::get(RetTy, /*isVarArg*/ false);
  StringRef FuncName = "__rust_offload_device_image";
  FunctionCallee FuncC = M.getOrInsertFunction(FuncName, FuncTy);
  auto *Func = cast<Function>(FuncC.getCallee());

  IRBuilder<> Builder(BasicBlock::Create(C, "entry", Func));
  auto *Size = ConstantInt::get(IntPtrTy, Image.size());
  auto *RetStruct = ConstantStruct::get(RetTy, {Img, Size});
  Builder.CreateRet(RetStruct);

  // This is added to `@llvm.used` in order to retain it at linking.
  // This is because right now nothing uses `__rust_offload_device_image`
  // and when linking this with `--gc-sections` the section of the function
  // is discarded since it has no references.
  appendToUsed(M, Func);

  return true;
}
