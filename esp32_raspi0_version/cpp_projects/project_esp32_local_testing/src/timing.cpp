#include <time.h>
#include "timing.hpp"

uint64_t getCurrentTimeInNanoSeconds()
{
    //dh a timespec struct
    struct timespec cTimeSpec;

    //dh get time
    clock_gettime(CLOCK_REALTIME, &cTimeSpec);

    //dh leave with result
    return ( 1000000000ull * cTimeSpec.tv_sec ) + cTimeSpec.tv_nsec;
}
