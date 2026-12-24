#pragma once

// Self-contained ABI-compatible OpenXLA PJRT C API header for Google Cloud TPU (`libtpu.so`).
// Field order in `PJRT_Api` and all `PJRT_*_Args` structs matches upstream
// `openxla/xla/pjrt/c/pjrt_c_api.h` so binaries compiled with this header can `dlopen`
// Google's `libtpu.so` directly without requiring TensorFlow/XLA/JAX build headers.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef PJRT_STRUCT_SIZE
#define PJRT_STRUCT_SIZE(struct_type, last_field) \
    (offsetof(struct_type, last_field) + sizeof(((struct_type*)0)->last_field))
#endif

#define PJRT_API_MAJOR 0
#define PJRT_API_MINOR 54

// ============================================================================
// Opaque PJRT Handles
// ============================================================================
typedef struct PJRT_Error PJRT_Error;
typedef struct PJRT_Event PJRT_Event;
typedef struct PJRT_Client PJRT_Client;
typedef struct PJRT_Device PJRT_Device;
typedef struct PJRT_DeviceDescription PJRT_DeviceDescription;
typedef struct PJRT_Memory PJRT_Memory;
typedef struct PJRT_Executable PJRT_Executable;
typedef struct PJRT_LoadedExecutable PJRT_LoadedExecutable;
typedef struct PJRT_Buffer PJRT_Buffer;
typedef struct PJRT_ExecuteContext PJRT_ExecuteContext;
typedef struct PJRT_MultiSlice_Config PJRT_MultiSlice_Config;
typedef struct PJRT_SerializedExecutable PJRT_SerializedExecutable;
typedef struct PJRT_TopologyDescription PJRT_TopologyDescription;
typedef struct PJRT_SendCallbackInfo PJRT_SendCallbackInfo;
typedef struct PJRT_RecvCallbackInfo PJRT_RecvCallbackInfo;
typedef struct PJRT_HloOutputCallbackInfo PJRT_HloOutputCallbackInfo;
typedef struct PJRT_KVStoreInterface PJRT_KVStoreInterface;

// ============================================================================
// Extensions & Versioning
// ============================================================================
typedef enum {
    PJRT_Extension_Type_Gpu_Custom_Call = 0,
    PJRT_Extension_Type_Profiler        = 1,
    PJRT_Extension_Type_Custom_Partitioner = 2,
    PJRT_Extension_Type_Stream          = 3,
    PJRT_Extension_Type_Layouts         = 4,
    PJRT_Extension_Type_FFI             = 5,
    PJRT_Extension_Type_MemoryDescriptions = 6,
    PJRT_Extension_Type_Triton          = 7,
    PJRT_Extension_Type_RawBuffer       = 8,
    PJRT_Extension_Type_PhaseCompile    = 9,
} PJRT_Extension_Type;

typedef struct PJRT_Extension_Base {
    size_t                      struct_size;
    PJRT_Extension_Type         type;
    struct PJRT_Extension_Base* next;
} PJRT_Extension_Base;

typedef struct PJRT_Api_Version {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    int                  major_version; // out
    int                  minor_version; // out
} PJRT_Api_Version;
#define PJRT_Api_Version_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Api_Version, minor_version)

// ============================================================================
// Enums (Exact upstream OpenXLA values)
// ============================================================================
typedef enum {
    PJRT_Error_Code_CANCELLED           = 1,
    PJRT_Error_Code_UNKNOWN             = 2,
    PJRT_Error_Code_INVALID_ARGUMENT    = 3,
    PJRT_Error_Code_DEADLINE_EXCEEDED   = 4,
    PJRT_Error_Code_NOT_FOUND           = 5,
    PJRT_Error_Code_ALREADY_EXISTS      = 6,
    PJRT_Error_Code_PERMISSION_DENIED   = 7,
    PJRT_Error_Code_RESOURCE_EXHAUSTED  = 8,
    PJRT_Error_Code_FAILED_PRECONDITION = 9,
    PJRT_Error_Code_ABORTED             = 10,
    PJRT_Error_Code_OUT_OF_RANGE        = 11,
    PJRT_Error_Code_UNIMPLEMENTED       = 12,
    PJRT_Error_Code_INTERNAL            = 13,
    PJRT_Error_Code_UNAVAILABLE         = 14,
    PJRT_Error_Code_DATA_LOSS           = 15,
    PJRT_Error_Code_UNAUTHENTICATED     = 16,
} PJRT_Error_Code;

typedef enum {
    PJRT_Buffer_Type_INVALID = 0,
    PJRT_Buffer_Type_PRED    = 1,
    PJRT_Buffer_Type_S8      = 2,
    PJRT_Buffer_Type_S16     = 3,
    PJRT_Buffer_Type_S32     = 4,
    PJRT_Buffer_Type_S64     = 5,
    PJRT_Buffer_Type_U8      = 6,
    PJRT_Buffer_Type_U16     = 7,
    PJRT_Buffer_Type_U32     = 8,
    PJRT_Buffer_Type_U64     = 9,
    PJRT_Buffer_Type_F16     = 10,
    PJRT_Buffer_Type_F32     = 11,
    PJRT_Buffer_Type_F64     = 12,
    PJRT_Buffer_Type_BF16    = 13,
    PJRT_Buffer_Type_C64     = 14,
    PJRT_Buffer_Type_C128    = 15,
    PJRT_Buffer_Type_F8E5M2  = 16,
    PJRT_Buffer_Type_F8E4M3FN = 17,
} PJRT_Buffer_Type;

typedef enum {
    PJRT_HostBufferSemantics_kImmutableOnlyDuringCall         = 0,
    PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes = 1,
    PJRT_HostBufferSemantics_kImmutableZeroCopy               = 2,
    PJRT_HostBufferSemantics_kMutableZeroCopy                 = 3,
} PJRT_HostBufferSemantics;

typedef enum {
    PJRT_NamedValue_kString     = 0,
    PJRT_NamedValue_kInt64      = 1,
    PJRT_NamedValue_kInt64List  = 2,
    PJRT_NamedValue_kFloat      = 3,
    PJRT_NamedValue_kBool       = 4,
} PJRT_NamedValue_Type;

typedef struct PJRT_NamedValue {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    const char*          name;
    size_t               name_size;
    PJRT_NamedValue_Type type;
    union {
        const char*    string_value;
        int64_t        int64_value;
        const int64_t* int64_array_value;
        float          float_value;
        bool           bool_value;
    };
    size_t value_size;
} PJRT_NamedValue;
#define PJRT_NamedValue_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_NamedValue, value_size)

typedef enum {
    PJRT_Buffer_MemoryLayout_Type_Tiled   = 0,
    PJRT_Buffer_MemoryLayout_Type_Strides = 1,
} PJRT_Buffer_MemoryLayout_Type;

typedef struct PJRT_Buffer_MemoryLayout_Tiled {
    size_t         struct_size;
    PJRT_Extension_Base* extension_start;
    const int64_t* minor_to_major;
    size_t         minor_to_major_size;
    const int64_t* tile_dims;
    const size_t*  tile_dim_sizes;
    size_t         num_tiles;
} PJRT_Buffer_MemoryLayout_Tiled;

typedef struct PJRT_Buffer_MemoryLayout_Strides {
    size_t         struct_size;
    PJRT_Extension_Base* extension_start;
    const int64_t* byte_strides;
    size_t         num_byte_strides;
} PJRT_Buffer_MemoryLayout_Strides;

typedef struct PJRT_Buffer_MemoryLayout {
    size_t                        struct_size;
    PJRT_Extension_Base*          extension_start;
    PJRT_Buffer_MemoryLayout_Type type;
    union {
        PJRT_Buffer_MemoryLayout_Tiled   tiled;
        PJRT_Buffer_MemoryLayout_Strides strides;
    };
} PJRT_Buffer_MemoryLayout;

// ============================================================================
// Callbacks
// ============================================================================
typedef void (*PJRT_Event_OnReadyCallback)(PJRT_Error* error, void* user_arg);

typedef struct PJRT_KeyValueGetCallback_Args PJRT_KeyValueGetCallback_Args;
typedef struct PJRT_KeyValueTryGetCallback_Args PJRT_KeyValueTryGetCallback_Args;
typedef struct PJRT_KeyValuePutCallback_Args PJRT_KeyValuePutCallback_Args;
typedef PJRT_Error* (*PJRT_KeyValueGetCallback)(PJRT_KeyValueGetCallback_Args* args);
typedef PJRT_Error* (*PJRT_KeyValueTryGetCallback)(PJRT_KeyValueTryGetCallback_Args* args);
typedef PJRT_Error* (*PJRT_KeyValuePutCallback)(PJRT_KeyValuePutCallback_Args* args);

// ============================================================================
// Error Args & Functions
// ============================================================================
typedef struct PJRT_Error_Destroy_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Error*          error;
} PJRT_Error_Destroy_Args;
#define PJRT_Error_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Error_Destroy_Args, error)
typedef void PJRT_Error_Destroy(PJRT_Error_Destroy_Args* args);

typedef struct PJRT_Error_Message_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    const PJRT_Error*    error;
    const char*          message;      // out
    size_t               message_size; // out
} PJRT_Error_Message_Args;
#define PJRT_Error_Message_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Error_Message_Args, message_size)
typedef void PJRT_Error_Message(PJRT_Error_Message_Args* args);

typedef struct PJRT_Error_GetCode_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    const PJRT_Error*    error;
    PJRT_Error_Code      code; // out
} PJRT_Error_GetCode_Args;
#define PJRT_Error_GetCode_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Error_GetCode_Args, code)
typedef PJRT_Error* PJRT_Error_GetCode(PJRT_Error_GetCode_Args* args);

// ============================================================================
// Plugin Args & Functions
// ============================================================================
typedef struct PJRT_Plugin_Initialize_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
} PJRT_Plugin_Initialize_Args;
#define PJRT_Plugin_Initialize_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Plugin_Initialize_Args, extension_start)
typedef PJRT_Error* PJRT_Plugin_Initialize(PJRT_Plugin_Initialize_Args* args);

typedef struct PJRT_Plugin_Attributes_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    const PJRT_NamedValue* attributes;     // out
    size_t                 num_attributes; // out
} PJRT_Plugin_Attributes_Args;
#define PJRT_Plugin_Attributes_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Plugin_Attributes_Args, num_attributes)
typedef PJRT_Error* PJRT_Plugin_Attributes(PJRT_Plugin_Attributes_Args* args);

// ============================================================================
// Event Args & Functions
// ============================================================================
typedef struct PJRT_Event_Destroy_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Event*          event;
} PJRT_Event_Destroy_Args;
#define PJRT_Event_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Event_Destroy_Args, event)
typedef PJRT_Error* PJRT_Event_Destroy(PJRT_Event_Destroy_Args* args);

typedef struct PJRT_Event_IsReady_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Event*          event;
    bool                 is_ready; // out
} PJRT_Event_IsReady_Args;
#define PJRT_Event_IsReady_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Event_IsReady_Args, is_ready)
typedef PJRT_Error* PJRT_Event_IsReady(PJRT_Event_IsReady_Args* args);

typedef struct PJRT_Event_Error_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Event*          event;
} PJRT_Event_Error_Args;
#define PJRT_Event_Error_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Event_Error_Args, event)
typedef PJRT_Error* PJRT_Event_Error(PJRT_Event_Error_Args* args);

typedef struct PJRT_Event_Await_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Event*          event;
} PJRT_Event_Await_Args;
#define PJRT_Event_Await_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Event_Await_Args, event)
typedef PJRT_Error* PJRT_Event_Await(PJRT_Event_Await_Args* args);

typedef struct PJRT_Event_OnReady_Args {
    size_t                     struct_size;
    PJRT_Extension_Base*       extension_start;
    PJRT_Event*                event;
    PJRT_Event_OnReadyCallback callback;
    void*                      user_arg;
} PJRT_Event_OnReady_Args;
#define PJRT_Event_OnReady_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Event_OnReady_Args, user_arg)
typedef PJRT_Error* PJRT_Event_OnReady(PJRT_Event_OnReady_Args* args);

// ============================================================================
// Program & Client Args & Functions
// ============================================================================
typedef struct PJRT_Program {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    char*                code;
    size_t               code_size;
    const char*          format;
    size_t               format_size;
} PJRT_Program;
#define PJRT_Program_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Program, format_size)

typedef struct PJRT_Client_Create_Args {
    size_t                      struct_size;
    PJRT_Extension_Base*        extension_start;
    const PJRT_NamedValue*      create_options;
    size_t                      num_options;
    PJRT_KeyValueGetCallback    kv_get_callback;
    void*                       kv_get_user_arg;
    PJRT_KeyValuePutCallback    kv_put_callback;
    void*                       kv_put_user_arg;
    PJRT_Client*                client; // out
    PJRT_KeyValueTryGetCallback kv_try_get_callback;
    void*                       kv_try_get_user_arg;
} PJRT_Client_Create_Args;
// Up to `client` is accepted by all PJRT versions >= 0.1
#define PJRT_Client_Create_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_Create_Args, client)
typedef PJRT_Error* PJRT_Client_Create(PJRT_Client_Create_Args* args);

typedef struct PJRT_Client_Destroy_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
} PJRT_Client_Destroy_Args;
#define PJRT_Client_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_Destroy_Args, client)
typedef PJRT_Error* PJRT_Client_Destroy(PJRT_Client_Destroy_Args* args);

typedef struct PJRT_Client_PlatformName_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    const char*          platform_name;      // out
    size_t               platform_name_size; // out
} PJRT_Client_PlatformName_Args;
#define PJRT_Client_PlatformName_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_PlatformName_Args, platform_name_size)
typedef PJRT_Error* PJRT_Client_PlatformName(PJRT_Client_PlatformName_Args* args);

typedef struct PJRT_Client_ProcessIndex_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    int                  process_index; // out
} PJRT_Client_ProcessIndex_Args;
#define PJRT_Client_ProcessIndex_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_ProcessIndex_Args, process_index)
typedef PJRT_Error* PJRT_Client_ProcessIndex(PJRT_Client_ProcessIndex_Args* args);

typedef struct PJRT_Client_PlatformVersion_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    const char*          platform_version;      // out
    size_t               platform_version_size; // out
} PJRT_Client_PlatformVersion_Args;
#define PJRT_Client_PlatformVersion_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_PlatformVersion_Args, platform_version_size)
typedef PJRT_Error* PJRT_Client_PlatformVersion(PJRT_Client_PlatformVersion_Args* args);

typedef struct PJRT_Client_Devices_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    PJRT_Device* const*  devices;     // out
    size_t               num_devices; // out
} PJRT_Client_Devices_Args;
#define PJRT_Client_Devices_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_Devices_Args, num_devices)
typedef PJRT_Error* PJRT_Client_Devices(PJRT_Client_Devices_Args* args);

typedef struct PJRT_Client_AddressableDevices_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    PJRT_Device* const*  addressable_devices;     // out
    size_t               num_addressable_devices; // out
} PJRT_Client_AddressableDevices_Args;
#define PJRT_Client_AddressableDevices_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_AddressableDevices_Args, num_addressable_devices)
typedef PJRT_Error* PJRT_Client_AddressableDevices(PJRT_Client_AddressableDevices_Args* args);

typedef struct PJRT_Client_LookupDevice_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    int                  id;
    PJRT_Device*         device; // out
} PJRT_Client_LookupDevice_Args;
typedef PJRT_Error* PJRT_Client_LookupDevice(PJRT_Client_LookupDevice_Args* args);

typedef struct PJRT_Client_LookupAddressableDevice_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    int                  local_hardware_id;
    PJRT_Device*         addressable_device; // out
} PJRT_Client_LookupAddressableDevice_Args;
typedef PJRT_Error* PJRT_Client_LookupAddressableDevice(PJRT_Client_LookupAddressableDevice_Args* args);

typedef struct PJRT_Client_AddressableMemories_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    PJRT_Memory* const*  addressable_memories;     // out
    size_t               num_addressable_memories; // out
} PJRT_Client_AddressableMemories_Args;
typedef PJRT_Error* PJRT_Client_AddressableMemories(PJRT_Client_AddressableMemories_Args* args);

typedef struct PJRT_Client_Compile_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_Client*           client;
    const PJRT_Program*    program;
    const char*            compile_options;
    size_t                 compile_options_size;
    PJRT_LoadedExecutable* executable; // out
} PJRT_Client_Compile_Args;
#define PJRT_Client_Compile_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Client_Compile_Args, executable)
typedef PJRT_Error* PJRT_Client_Compile(PJRT_Client_Compile_Args* args);

typedef struct PJRT_Client_DefaultDeviceAssignment_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Client*         client;
    int                  num_replicas;
    int                  num_partitions;
    size_t               default_assignment_size;
    int*                 default_assignment; // in/out
} PJRT_Client_DefaultDeviceAssignment_Args;
typedef PJRT_Error* PJRT_Client_DefaultDeviceAssignment(PJRT_Client_DefaultDeviceAssignment_Args* args);

typedef struct PJRT_Client_BufferFromHostBuffer_Args {
    size_t                    struct_size;
    PJRT_Extension_Base*      extension_start;
    PJRT_Client*              client;
    const void*               data;
    PJRT_Buffer_Type          type;
    const int64_t*            dims;
    size_t                    num_dims;
    const int64_t*            byte_strides;
    size_t                    num_byte_strides;
    PJRT_HostBufferSemantics  host_buffer_semantics;
    PJRT_Device*              device;
    PJRT_Memory*              memory;
    PJRT_Buffer_MemoryLayout* device_layout;
    PJRT_Event*               done_with_host_buffer; // out
    PJRT_Buffer*              buffer;                // out
} PJRT_Client_BufferFromHostBuffer_Args;
#define PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE \
    PJRT_STRUCT_SIZE(PJRT_Client_BufferFromHostBuffer_Args, buffer)
typedef PJRT_Error* PJRT_Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args* args);

// ============================================================================
// DeviceDescription, Device & Memory Args & Functions
// ============================================================================
typedef struct PJRT_DeviceDescription_Id_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    int                     id; // out
} PJRT_DeviceDescription_Id_Args;
typedef PJRT_Error* PJRT_DeviceDescription_Id(PJRT_DeviceDescription_Id_Args* args);

typedef struct PJRT_DeviceDescription_ProcessIndex_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    int                     process_index; // out
} PJRT_DeviceDescription_ProcessIndex_Args;
typedef PJRT_Error* PJRT_DeviceDescription_ProcessIndex(PJRT_DeviceDescription_ProcessIndex_Args* args);

typedef struct PJRT_DeviceDescription_Attributes_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    size_t                  num_attributes; // out
    const PJRT_NamedValue*  attributes;     // out
} PJRT_DeviceDescription_Attributes_Args;
typedef PJRT_Error* PJRT_DeviceDescription_Attributes(PJRT_DeviceDescription_Attributes_Args* args);

typedef struct PJRT_DeviceDescription_Kind_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    const char*             device_kind;      // out
    size_t                  device_kind_size; // out
} PJRT_DeviceDescription_Kind_Args;
#define PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_DeviceDescription_Kind_Args, device_kind_size)
typedef PJRT_Error* PJRT_DeviceDescription_Kind(PJRT_DeviceDescription_Kind_Args* args);

typedef struct PJRT_DeviceDescription_DebugString_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    const char*             debug_string;      // out
    size_t                  debug_string_size; // out
} PJRT_DeviceDescription_DebugString_Args;
typedef PJRT_Error* PJRT_DeviceDescription_DebugString(PJRT_DeviceDescription_DebugString_Args* args);

typedef struct PJRT_DeviceDescription_ToString_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_DeviceDescription* device_description;
    const char*             to_string;      // out
    size_t                  to_string_size; // out
} PJRT_DeviceDescription_ToString_Args;
typedef PJRT_Error* PJRT_DeviceDescription_ToString(PJRT_DeviceDescription_ToString_Args* args);

typedef struct PJRT_Device_GetDescription_Args {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_Device*            device;
    PJRT_DeviceDescription* device_description; // out
} PJRT_Device_GetDescription_Args;
#define PJRT_Device_GetDescription_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Device_GetDescription_Args, device_description)
typedef PJRT_Error* PJRT_Device_GetDescription(PJRT_Device_GetDescription_Args* args);

typedef struct PJRT_Device_IsAddressable_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Device*         device;
    bool                 is_addressable; // out
} PJRT_Device_IsAddressable_Args;
typedef PJRT_Error* PJRT_Device_IsAddressable(PJRT_Device_IsAddressable_Args* args);

typedef struct PJRT_Device_LocalHardwareId_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Device*         device;
    int                  local_hardware_id; // out
} PJRT_Device_LocalHardwareId_Args;
typedef PJRT_Error* PJRT_Device_LocalHardwareId(PJRT_Device_LocalHardwareId_Args* args);

typedef struct PJRT_Device_AddressableMemories_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Device*         device;
    PJRT_Memory* const*  memories;     // out
    size_t               num_memories; // out
} PJRT_Device_AddressableMemories_Args;
typedef PJRT_Error* PJRT_Device_AddressableMemories(PJRT_Device_AddressableMemories_Args* args);

typedef struct PJRT_Device_DefaultMemory_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Device*         device;
    PJRT_Memory*         memory; // out
} PJRT_Device_DefaultMemory_Args;
typedef PJRT_Error* PJRT_Device_DefaultMemory(PJRT_Device_DefaultMemory_Args* args);

typedef struct PJRT_Device_MemoryStats_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Device*         device;
    int64_t              bytes_in_use;
    int64_t              peak_bytes_in_use;
    bool                 peak_bytes_in_use_is_set;
    int64_t              num_allocs;
    bool                 num_allocs_is_set;
    int64_t              largest_alloc_size;
    bool                 largest_alloc_size_is_set;
    int64_t              bytes_limit;
    bool                 bytes_limit_is_set;
    int64_t              bytes_reserved;
    bool                 bytes_reserved_is_set;
    int64_t              peak_bytes_reserved;
    bool                 peak_bytes_reserved_is_set;
    int64_t              largest_free_block_bytes;
    bool                 largest_free_block_bytes_is_set;
    int64_t              pool_bytes;
    bool                 pool_bytes_is_set;
    int64_t              peak_pool_bytes;
    bool                 peak_pool_bytes_is_set;
} PJRT_Device_MemoryStats_Args;
typedef PJRT_Error* PJRT_Device_MemoryStats(PJRT_Device_MemoryStats_Args* args);

typedef struct PJRT_Memory_Id_Args PJRT_Memory_Id_Args;
typedef struct PJRT_Memory_Kind_Args PJRT_Memory_Kind_Args;
typedef struct PJRT_Memory_DebugString_Args PJRT_Memory_DebugString_Args;
typedef struct PJRT_Memory_ToString_Args PJRT_Memory_ToString_Args;
typedef struct PJRT_Memory_AddressableByDevices_Args PJRT_Memory_AddressableByDevices_Args;
typedef PJRT_Error* PJRT_Memory_Id(PJRT_Memory_Id_Args* args);
typedef PJRT_Error* PJRT_Memory_Kind(PJRT_Memory_Kind_Args* args);
typedef PJRT_Error* PJRT_Memory_DebugString(PJRT_Memory_DebugString_Args* args);
typedef PJRT_Error* PJRT_Memory_ToString(PJRT_Memory_ToString_Args* args);
typedef PJRT_Error* PJRT_Memory_AddressableByDevices(PJRT_Memory_AddressableByDevices_Args* args);

// ============================================================================
// Executable & LoadedExecutable Args & Functions
// ============================================================================
typedef struct PJRT_Executable_Destroy_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Executable*     executable;
} PJRT_Executable_Destroy_Args;
#define PJRT_Executable_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Executable_Destroy_Args, executable)
typedef PJRT_Error* PJRT_Executable_Destroy(PJRT_Executable_Destroy_Args* args);

typedef struct PJRT_Executable_Name_Args PJRT_Executable_Name_Args;
typedef struct PJRT_Executable_NumReplicas_Args PJRT_Executable_NumReplicas_Args;
typedef struct PJRT_Executable_NumPartitions_Args PJRT_Executable_NumPartitions_Args;
typedef struct PJRT_Executable_NumOutputs_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Executable*     executable;
    size_t               num_outputs; // out
} PJRT_Executable_NumOutputs_Args;
#define PJRT_Executable_NumOutputs_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Executable_NumOutputs_Args, num_outputs)

typedef struct PJRT_Executable_SizeOfGeneratedCodeInBytes_Args PJRT_Executable_SizeOfGeneratedCodeInBytes_Args;
typedef struct PJRT_Executable_GetCostAnalysis_Args PJRT_Executable_GetCostAnalysis_Args;
typedef struct PJRT_Executable_OutputMemoryKinds_Args PJRT_Executable_OutputMemoryKinds_Args;
typedef struct PJRT_Executable_OptimizedProgram_Args PJRT_Executable_OptimizedProgram_Args;
typedef struct PJRT_Executable_Serialize_Args PJRT_Executable_Serialize_Args;
typedef struct PJRT_Executable_DeserializeAndLoad_Args PJRT_Executable_DeserializeAndLoad_Args;

typedef PJRT_Error* PJRT_Executable_Name(PJRT_Executable_Name_Args* args);
typedef PJRT_Error* PJRT_Executable_NumReplicas(PJRT_Executable_NumReplicas_Args* args);
typedef PJRT_Error* PJRT_Executable_NumPartitions(PJRT_Executable_NumPartitions_Args* args);
typedef PJRT_Error* PJRT_Executable_NumOutputs(PJRT_Executable_NumOutputs_Args* args);
typedef PJRT_Error* PJRT_Executable_SizeOfGeneratedCodeInBytes(PJRT_Executable_SizeOfGeneratedCodeInBytes_Args* args);
typedef PJRT_Error* PJRT_Executable_GetCostAnalysis(PJRT_Executable_GetCostAnalysis_Args* args);
typedef PJRT_Error* PJRT_Executable_OutputMemoryKinds(PJRT_Executable_OutputMemoryKinds_Args* args);
typedef PJRT_Error* PJRT_Executable_OptimizedProgram(PJRT_Executable_OptimizedProgram_Args* args);
typedef PJRT_Error* PJRT_Executable_Serialize(PJRT_Executable_Serialize_Args* args);
typedef PJRT_Error* PJRT_Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args* args);

typedef struct PJRT_LoadedExecutable_Destroy_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_LoadedExecutable* executable;
} PJRT_LoadedExecutable_Destroy_Args;
#define PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_LoadedExecutable_Destroy_Args, executable)
typedef PJRT_Error* PJRT_LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args* args);

typedef struct PJRT_LoadedExecutable_GetExecutable_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_LoadedExecutable* loaded_executable;
    PJRT_Executable*       executable; // out
} PJRT_LoadedExecutable_GetExecutable_Args;
#define PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE \
    PJRT_STRUCT_SIZE(PJRT_LoadedExecutable_GetExecutable_Args, executable)
typedef PJRT_Error* PJRT_LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args* args);

typedef struct PJRT_LoadedExecutable_AddressableDevices_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_LoadedExecutable* executable;
    PJRT_Device* const*    addressable_devices;     // out
    size_t                 num_addressable_devices; // out
} PJRT_LoadedExecutable_AddressableDevices_Args;
typedef PJRT_Error* PJRT_LoadedExecutable_AddressableDevices(PJRT_LoadedExecutable_AddressableDevices_Args* args);

typedef struct PJRT_LoadedExecutable_Delete_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_LoadedExecutable* executable;
} PJRT_LoadedExecutable_Delete_Args;
typedef PJRT_Error* PJRT_LoadedExecutable_Delete(PJRT_LoadedExecutable_Delete_Args* args);

typedef struct PJRT_LoadedExecutable_IsDeleted_Args {
    size_t                 struct_size;
    PJRT_Extension_Base*   extension_start;
    PJRT_LoadedExecutable* executable;
    bool                   is_deleted; // out
} PJRT_LoadedExecutable_IsDeleted_Args;
typedef PJRT_Error* PJRT_LoadedExecutable_IsDeleted(PJRT_LoadedExecutable_IsDeleted_Args* args);

typedef struct PJRT_ExecuteOptions {
    size_t                  struct_size;
    PJRT_Extension_Base*    extension_start;
    PJRT_SendCallbackInfo** send_callbacks;
    PJRT_RecvCallbackInfo** recv_callbacks;
    size_t                  num_send_ops;
    size_t                  num_recv_ops;
    int                     launch_id;
    const int64_t*          non_donatable_input_indices;
    size_t                  num_non_donatable_input_indices;
    PJRT_ExecuteContext*    context;
    const char*             call_location;
    size_t                  num_tasks;
    int*                    task_ids;
    int64_t*                incarnation_ids;
    PJRT_MultiSlice_Config* multi_slice_config;
} PJRT_ExecuteOptions;
#define PJRT_ExecuteOptions_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, num_non_donatable_input_indices)

typedef struct PJRT_LoadedExecutable_Execute_Args {
    size_t                    struct_size;
    PJRT_Extension_Base*      extension_start;
    PJRT_LoadedExecutable*    executable;
    PJRT_ExecuteOptions*      options;
    PJRT_Buffer* const* const* argument_lists;
    size_t                    num_devices;
    size_t                    num_args;
    PJRT_Buffer** const*      output_lists;           // in/out
    PJRT_Event**              device_complete_events; // in/out (optional)
    PJRT_Device*              execute_device;         // optional
} PJRT_LoadedExecutable_Execute_Args;
#define PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE \
    PJRT_STRUCT_SIZE(PJRT_LoadedExecutable_Execute_Args, execute_device)
typedef PJRT_Error* PJRT_LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args* args);

typedef struct PJRT_LoadedExecutable_Fingerprint_Args PJRT_LoadedExecutable_Fingerprint_Args;
typedef PJRT_Error* PJRT_LoadedExecutable_Fingerprint(PJRT_LoadedExecutable_Fingerprint_Args* args);

// ============================================================================
// Buffer Args & Functions
// ============================================================================
typedef struct PJRT_Buffer_Destroy_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
} PJRT_Buffer_Destroy_Args;
#define PJRT_Buffer_Destroy_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Buffer_Destroy_Args, buffer)
typedef PJRT_Error* PJRT_Buffer_Destroy(PJRT_Buffer_Destroy_Args* args);

typedef struct PJRT_Buffer_ElementType_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    PJRT_Buffer_Type     type; // out
} PJRT_Buffer_ElementType_Args;
#define PJRT_Buffer_ElementType_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Buffer_ElementType_Args, type)
typedef PJRT_Error* PJRT_Buffer_ElementType(PJRT_Buffer_ElementType_Args* args);

typedef struct PJRT_Buffer_Dimensions_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    const int64_t*       dims;     // out
    size_t               num_dims; // out
} PJRT_Buffer_Dimensions_Args;
#define PJRT_Buffer_Dimensions_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Buffer_Dimensions_Args, num_dims)
typedef PJRT_Error* PJRT_Buffer_Dimensions(PJRT_Buffer_Dimensions_Args* args);

typedef struct PJRT_Buffer_UnpaddedDimensions_Args PJRT_Buffer_UnpaddedDimensions_Args;
typedef struct PJRT_Buffer_DynamicDimensionIndices_Args PJRT_Buffer_DynamicDimensionIndices_Args;
typedef struct PJRT_Buffer_GetMemoryLayout_Args PJRT_Buffer_GetMemoryLayout_Args;

typedef struct PJRT_Buffer_OnDeviceSizeInBytes_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    size_t               on_device_size_in_bytes; // out
} PJRT_Buffer_OnDeviceSizeInBytes_Args;
#define PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE \
    PJRT_STRUCT_SIZE(PJRT_Buffer_OnDeviceSizeInBytes_Args, on_device_size_in_bytes)

typedef struct PJRT_Buffer_Device_Args PJRT_Buffer_Device_Args;
typedef struct PJRT_Buffer_Memory_Args PJRT_Buffer_Memory_Args;
typedef struct PJRT_Buffer_Delete_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
} PJRT_Buffer_Delete_Args;
typedef struct PJRT_Buffer_IsDeleted_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    bool                 is_deleted; // out
} PJRT_Buffer_IsDeleted_Args;
typedef struct PJRT_Buffer_CopyToDevice_Args PJRT_Buffer_CopyToDevice_Args;

typedef struct PJRT_Buffer_ToHostBuffer_Args {
    size_t                    struct_size;
    PJRT_Extension_Base*      extension_start;
    PJRT_Buffer*              src;
    PJRT_Buffer_MemoryLayout* host_layout; // optional
    void*                     dst;         // optional (nullptr queries dst_size)
    size_t                    dst_size;    // in/out
    PJRT_Event*               event;       // out
} PJRT_Buffer_ToHostBuffer_Args;
#define PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Buffer_ToHostBuffer_Args, event)

typedef struct PJRT_Buffer_IsOnCpu_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    bool                 is_on_cpu; // out
} PJRT_Buffer_IsOnCpu_Args;

typedef struct PJRT_Buffer_ReadyEvent_Args {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Buffer*         buffer;
    PJRT_Event*          event; // out
} PJRT_Buffer_ReadyEvent_Args;

typedef struct PJRT_Buffer_UnsafePointer_Args PJRT_Buffer_UnsafePointer_Args;
typedef struct PJRT_Buffer_IncreaseExternalReferenceCount_Args PJRT_Buffer_IncreaseExternalReferenceCount_Args;
typedef struct PJRT_Buffer_DecreaseExternalReferenceCount_Args PJRT_Buffer_DecreaseExternalReferenceCount_Args;
typedef struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args;

typedef PJRT_Error* PJRT_Buffer_UnpaddedDimensions(PJRT_Buffer_UnpaddedDimensions_Args* args);
typedef PJRT_Error* PJRT_Buffer_DynamicDimensionIndices(PJRT_Buffer_DynamicDimensionIndices_Args* args);
typedef PJRT_Error* PJRT_Buffer_GetMemoryLayout(PJRT_Buffer_GetMemoryLayout_Args* args);
typedef PJRT_Error* PJRT_Buffer_OnDeviceSizeInBytes(PJRT_Buffer_OnDeviceSizeInBytes_Args* args);
typedef PJRT_Error* PJRT_Buffer_Device(PJRT_Buffer_Device_Args* args);
typedef PJRT_Error* PJRT_Buffer_Memory(PJRT_Buffer_Memory_Args* args);
typedef PJRT_Error* PJRT_Buffer_Delete(PJRT_Buffer_Delete_Args* args);
typedef PJRT_Error* PJRT_Buffer_IsDeleted(PJRT_Buffer_IsDeleted_Args* args);
typedef PJRT_Error* PJRT_Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args* args);
typedef PJRT_Error* PJRT_Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args* args);
typedef PJRT_Error* PJRT_Buffer_IsOnCpu(PJRT_Buffer_IsOnCpu_Args* args);
typedef PJRT_Error* PJRT_Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args* args);
typedef PJRT_Error* PJRT_Buffer_UnsafePointer(PJRT_Buffer_UnsafePointer_Args* args);
typedef PJRT_Error* PJRT_Buffer_IncreaseExternalReferenceCount(PJRT_Buffer_IncreaseExternalReferenceCount_Args* args);
typedef PJRT_Error* PJRT_Buffer_DecreaseExternalReferenceCount(PJRT_Buffer_DecreaseExternalReferenceCount_Args* args);
typedef PJRT_Error* PJRT_Buffer_OpaqueDeviceMemoryDataPointer(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args* args);

// ============================================================================
// Master PJRT_Api Dispatch Table (Exact OpenXLA upstream field ordering!)
// ============================================================================
#define _LLMOO_PJRT_API_FIELD(fn) fn* fn

typedef struct PJRT_Api {
    size_t               struct_size;
    PJRT_Extension_Base* extension_start;
    PJRT_Api_Version     pjrt_api_version;

    // 1. Error
    _LLMOO_PJRT_API_FIELD(PJRT_Error_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_Error_Message);
    _LLMOO_PJRT_API_FIELD(PJRT_Error_GetCode);

    // 2. Plugin
    _LLMOO_PJRT_API_FIELD(PJRT_Plugin_Initialize);
    _LLMOO_PJRT_API_FIELD(PJRT_Plugin_Attributes);

    // 3. Event
    _LLMOO_PJRT_API_FIELD(PJRT_Event_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_Event_IsReady);
    _LLMOO_PJRT_API_FIELD(PJRT_Event_Error);
    _LLMOO_PJRT_API_FIELD(PJRT_Event_Await);
    _LLMOO_PJRT_API_FIELD(PJRT_Event_OnReady);

    // 4. Client
    _LLMOO_PJRT_API_FIELD(PJRT_Client_Create);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_PlatformName);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_ProcessIndex);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_PlatformVersion);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_Devices);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_AddressableDevices);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_LookupDevice);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_LookupAddressableDevice);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_AddressableMemories);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_Compile);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_DefaultDeviceAssignment);
    _LLMOO_PJRT_API_FIELD(PJRT_Client_BufferFromHostBuffer);

    // 5. DeviceDescription
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_Id);
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_ProcessIndex);
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_Attributes);
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_Kind);
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_DebugString);
    _LLMOO_PJRT_API_FIELD(PJRT_DeviceDescription_ToString);

    // 6. Device
    _LLMOO_PJRT_API_FIELD(PJRT_Device_GetDescription);
    _LLMOO_PJRT_API_FIELD(PJRT_Device_IsAddressable);
    _LLMOO_PJRT_API_FIELD(PJRT_Device_LocalHardwareId);
    _LLMOO_PJRT_API_FIELD(PJRT_Device_AddressableMemories);
    _LLMOO_PJRT_API_FIELD(PJRT_Device_DefaultMemory);
    _LLMOO_PJRT_API_FIELD(PJRT_Device_MemoryStats);

    // 7. Memory
    _LLMOO_PJRT_API_FIELD(PJRT_Memory_Id);
    _LLMOO_PJRT_API_FIELD(PJRT_Memory_Kind);
    _LLMOO_PJRT_API_FIELD(PJRT_Memory_DebugString);
    _LLMOO_PJRT_API_FIELD(PJRT_Memory_ToString);
    _LLMOO_PJRT_API_FIELD(PJRT_Memory_AddressableByDevices);

    // 8. Executable & LoadedExecutable
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_Name);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_NumReplicas);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_NumPartitions);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_NumOutputs);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_SizeOfGeneratedCodeInBytes);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_GetCostAnalysis);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_OutputMemoryKinds);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_OptimizedProgram);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_Serialize);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_GetExecutable);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_AddressableDevices);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_Delete);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_IsDeleted);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_Execute);
    _LLMOO_PJRT_API_FIELD(PJRT_Executable_DeserializeAndLoad);
    _LLMOO_PJRT_API_FIELD(PJRT_LoadedExecutable_Fingerprint);

    // 9. Buffer
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_Destroy);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_ElementType);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_Dimensions);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_UnpaddedDimensions);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_DynamicDimensionIndices);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_GetMemoryLayout);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_OnDeviceSizeInBytes);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_Device);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_Memory);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_Delete);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_IsDeleted);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_CopyToDevice);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_ToHostBuffer);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_IsOnCpu);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_ReadyEvent);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_UnsafePointer);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_IncreaseExternalReferenceCount);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_DecreaseExternalReferenceCount);
    _LLMOO_PJRT_API_FIELD(PJRT_Buffer_OpaqueDeviceMemoryDataPointer);
} PJRT_Api;

#undef _LLMOO_PJRT_API_FIELD
#define PJRT_Api_STRUCT_SIZE PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Buffer_OpaqueDeviceMemoryDataPointer)

// Plugin shared-library entry point exported by `libtpu.so`
typedef const PJRT_Api* (*PJRT_GetPjrtApiFn)(void);

#ifdef __cplusplus
} // extern "C"

namespace llmoo::tpu {

// Register/query an in-process PJRT_Api plugin (for local testing without physical TPU hardware).
// Pass nullptr to clear registration and resume normal `dlopen("libtpu.so")` discovery.
void register_inprocess_pjrt_api(const PJRT_Api* api);
const PJRT_Api* get_inprocess_pjrt_api();

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // IEEE round-to-nearest-even for BF16
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline size_t pjrt_buffer_type_size(PJRT_Buffer_Type dt) noexcept {
    switch (dt) {
        case PJRT_Buffer_Type_PRED:
        case PJRT_Buffer_Type_S8:
        case PJRT_Buffer_Type_U8:
        case PJRT_Buffer_Type_F8E5M2:
        case PJRT_Buffer_Type_F8E4M3FN: return 1;
        case PJRT_Buffer_Type_S16:
        case PJRT_Buffer_Type_U16:
        case PJRT_Buffer_Type_F16:
        case PJRT_Buffer_Type_BF16:     return 2;
        case PJRT_Buffer_Type_S32:
        case PJRT_Buffer_Type_U32:
        case PJRT_Buffer_Type_F32:      return 4;
        case PJRT_Buffer_Type_S64:
        case PJRT_Buffer_Type_U64:
        case PJRT_Buffer_Type_F64:
        case PJRT_Buffer_Type_C64:      return 8;
        case PJRT_Buffer_Type_C128:     return 16;
        default:                        return 4;
    }
}

inline const char* pjrt_buffer_type_mlir_name(PJRT_Buffer_Type dt) noexcept {
    switch (dt) {
        case PJRT_Buffer_Type_PRED: return "i1";
        case PJRT_Buffer_Type_S8:   return "i8";
        case PJRT_Buffer_Type_S16:  return "i16";
        case PJRT_Buffer_Type_S32:  return "i32";
        case PJRT_Buffer_Type_S64:  return "i64";
        case PJRT_Buffer_Type_U8:   return "ui8";
        case PJRT_Buffer_Type_U16:  return "ui16";
        case PJRT_Buffer_Type_U32:  return "ui32";
        case PJRT_Buffer_Type_U64:  return "ui64";
        case PJRT_Buffer_Type_F16:  return "f16";
        case PJRT_Buffer_Type_F32:  return "f32";
        case PJRT_Buffer_Type_F64:  return "f64";
        case PJRT_Buffer_Type_BF16: return "bf16";
        default:                    return "f32";
    }
}

// Serialize minimal xla::CompileOptionsProto binary protobuf without requiring libprotobuf:
//   message CompileOptionsProto {
//     ExecutableBuildOptionsProto executable_build_options = 3; // tag = (3<<3)|2 = 0x1a
//   }
//   message ExecutableBuildOptionsProto {
//     int64 num_replicas   = 4; // tag = (4<<3)|0 = 0x20
//     int64 num_partitions = 5; // tag = (5<<3)|0 = 0x28
//   }
inline std::vector<uint8_t> build_compile_options_proto(int num_replicas = 1, int num_partitions = 1) {
    auto encode_varint = [](std::vector<uint8_t>& dst, uint64_t v) {
        do {
            uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
            v >>= 7;
            if (v != 0) b |= 0x80u;
            dst.push_back(b);
        } while (v != 0);
    };
    std::vector<uint8_t> build_opts;
    build_opts.push_back(0x20u); // field 4 (num_replicas), varint
    encode_varint(build_opts, static_cast<uint64_t>(num_replicas > 0 ? num_replicas : 1));
    build_opts.push_back(0x28u); // field 5 (num_partitions), varint
    encode_varint(build_opts, static_cast<uint64_t>(num_partitions > 0 ? num_partitions : 1));

    std::vector<uint8_t> out;
    out.push_back(0x1Au); // field 3 (executable_build_options), length-delimited
    encode_varint(out, build_opts.size());
    out.insert(out.end(), build_opts.begin(), build_opts.end());
    return out;
}

} // namespace llmoo::tpu
#endif
