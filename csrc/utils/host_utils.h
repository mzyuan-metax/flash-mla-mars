#pragma once


namespace flash {

inline __host__ hcDeviceProp_t hcGetCurrentDeviceProperties() {
    int deviceId{};
    hcGetDevice(&deviceId);
    hcDeviceProp_t dprops;
    hcGetDeviceProperties(&dprops, deviceId);
    return dprops;
}

inline __host__ int hcGetCurrentDeviceArch() {
    int deviceId{};
    hcGetDevice(&deviceId);
    hcDeviceProp_t dprops;
    hcGetDeviceProperties(&dprops, deviceId);
    return dprops.major * 100 + dprops.minor;
}

}