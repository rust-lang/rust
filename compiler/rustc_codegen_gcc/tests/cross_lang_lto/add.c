#include <stdint.h>

uint32_t my_add(uint32_t a, uint32_t b) {
    return a + b;
}

uint32_t my_read_from_rust(const uint32_t *value);

uint32_t call_rust(const uint32_t *value) {
    return my_read_from_rust(value);
}
