# Pin MSVC to this specific version (as a workaround for #166301)
$vcvars_ver=14.44

# #166301 only affects x86_64 jobs
if ($env:CI_JOB_NAME -Match 'x86_64') {
    $host_arch="x64"
} else {
    exit 0
}

# vswhere.exe is used to find Visual Studio directories.
$vswhere="${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"

# LLVM needs the ATL libraries, so make sure we have them.
$atl_include = &$vswhere -find **\atlbase.h | Split-Path -parent
$atl_lib = "$(Split-Path -parent $atl_include)\lib\$host_arch"
$env:INCLUDE += ";$atl_include"
$env:LIB += ";$atl_lib"

# vcvarsall.bat sets up the environment so everything should use the given versions
$vcvarsall=&$vswhere -find **\vcvarsall.bat
cd $(Split-Path -parent $vcvarsall)
# Run vcvarsall first so any errors are printed
cmd /c "vcvarsall.bat $host_arch -vcvars_ver=$vcvars_ver"
# Then run it again to capture the environment and export any differences.
$old = cmd /c set
$new = cmd /c "vcvarsall.bat $host_arch -vcvars_ver=$vcvars_ver > nul && set"
foreach ($entry in (Compare-Object $new $old).InputObject) {
    echo $entry >> $env:GITHUB_ENV
}
