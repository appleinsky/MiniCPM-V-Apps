#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct o55_times {
    int64_t mm, gdn, moe, other, wait, nodes, calls, attention, head;
};
void o55_measure(struct o55_times *counter);
#ifdef __cplusplus
}
#endif
