#include "llmoo/llmoo.hpp"
#include "llmoo/backend/pjrt_c_api_minimal.hpp"
#include "../src/backend/tpu/tpu_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string asset_path(const std::string& rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return rel;
#endif
}

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 34, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 34;
        write_u16_le(bp, f32_to_f16(d));
        for (size_t i = 0; i < 32; ++i) {
            int q = std::clamp(static_cast<int>(std::lround(src[b * 32 + i] * id)), -127, 127);
            bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q4_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 18, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 18;
        write_u16_le(bp, f32_to_f16(d));
        for (size_t j = 0; j < 16; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j] * id)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j + 16] * id)) + 8, 0, 15);
            bp[2 + j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
    return out;
}

// ============================================================================
// Instrumented In-Process Reference PJRT C API Plugin (`GetPjrtApi()`)
// Validates struct sizes, binary CompileOptionsProto, StableHLO MLIR grammar,
// HBM buffer lifecycle, and executes compiled StableHLO over device PJRT_Buffers!
// ============================================================================
namespace test_pjrt {

struct PluginState {
    std::string device_kind = "TPU v6e";

    int plugin_init_calls        = 0;
    int client_create_calls      = 0;
    int client_destroy_calls     = 0;
    int buffer_from_host_calls   = 0;
    int buffer_destroy_calls     = 0;
    int buffer_on_device_calls   = 0;
    int to_host_calls            = 0;
    int compile_calls            = 0;
    int execute_calls            = 0;
    int exec_destroy_calls       = 0;
    int event_await_calls        = 0;
    int event_destroy_calls      = 0;
    int struct_size_failures     = 0;
    int active_hbm_buffers       = 0;

    std::string                      last_program_format;
    std::vector<uint8_t>             last_compile_options;
    std::string                      last_mlir_code;
    llmoo::tpu::StableHloValidationReport last_validation;
};

PluginState* g_state = nullptr;

struct ErrorObj {
    PJRT_Error_Code code = PJRT_Error_Code_INTERNAL;
    std::string     msg;
};

struct EventObj {
    bool ready = true;
};

struct DevDescObj {
    std::string kind;
};

struct DevObj {
    DevDescObj desc;
};

struct ClientObj {
    DevObj       dev;
    PJRT_Device* dev_ptrs[1] = {nullptr};
    explicit ClientObj(const std::string& kind) {
        dev.desc.kind = kind;
        dev_ptrs[0]   = reinterpret_cast<PJRT_Device*>(&dev);
    }
};

struct BufferObj {
    llmoo::tpu::RefTensor tensor;
};

struct ExecObj {
    std::shared_ptr<llmoo::tpu::RefStableHloProgram> prog;
    size_t                                           num_outputs = 0;
};

struct LoadedExecObj {
    ExecObj exec;
};

PJRT_Error* make_err(PJRT_Error_Code c, std::string msg) {
    return reinterpret_cast<PJRT_Error*>(new ErrorObj{c, std::move(msg)});
}

bool check_sz(size_t got, size_t expected) {
    if (got < expected) {
        if (g_state) ++g_state->struct_size_failures;
        return false;
    }
    return true;
}

void err_destroy(PJRT_Error_Destroy_Args* a) {
    if (a && a->error) delete reinterpret_cast<ErrorObj*>(a->error);
}

void err_message(PJRT_Error_Message_Args* a) {
    if (!a || !a->error) return;
    const auto* e = reinterpret_cast<const ErrorObj*>(a->error);
    a->message      = e->msg.c_str();
    a->message_size = e->msg.size();
}

PJRT_Error* err_code(PJRT_Error_GetCode_Args* a) {
    if (a && a->error) a->code = reinterpret_cast<const ErrorObj*>(a->error)->code;
    return nullptr;
}

PJRT_Error* plugin_init(PJRT_Plugin_Initialize_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Plugin_Initialize_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Plugin_Initialize_Args size");
    }
    if (g_state) ++g_state->plugin_init_calls;
    return nullptr;
}

PJRT_Error* event_destroy(PJRT_Event_Destroy_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Event_Destroy_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Event_Destroy_Args size");
    }
    if (g_state) ++g_state->event_destroy_calls;
    delete reinterpret_cast<EventObj*>(a->event);
    return nullptr;
}

PJRT_Error* event_is_ready(PJRT_Event_IsReady_Args* a) {
    if (a) a->is_ready = true;
    return nullptr;
}

PJRT_Error* event_error(PJRT_Event_Error_Args*) { return nullptr; }

PJRT_Error* event_await(PJRT_Event_Await_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Event_Await_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Event_Await_Args size");
    }
    if (g_state) ++g_state->event_await_calls;
    return nullptr;
}

PJRT_Error* client_create(PJRT_Client_Create_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_Create_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Client_Create_Args size");
    }
    if (g_state) ++g_state->client_create_calls;
    a->client = reinterpret_cast<PJRT_Client*>(new ClientObj(g_state ? g_state->device_kind : "TPU v6e"));
    return nullptr;
}

PJRT_Error* client_destroy(PJRT_Client_Destroy_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_Destroy_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Client_Destroy_Args size");
    }
    if (g_state) ++g_state->client_destroy_calls;
    delete reinterpret_cast<ClientObj*>(a->client);
    return nullptr;
}

PJRT_Error* client_platform_name(PJRT_Client_PlatformName_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_PlatformName_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Client_PlatformName_Args size");
    }
    static const char kPlat[] = "tpu";
    a->platform_name      = kPlat;
    a->platform_name_size = sizeof(kPlat) - 1;
    return nullptr;
}

PJRT_Error* client_devices(PJRT_Client_Devices_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_Devices_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Client_Devices_Args size");
    }
    auto* c = reinterpret_cast<ClientObj*>(a->client);
    a->devices     = c->dev_ptrs;
    a->num_devices = 1;
    return nullptr;
}

PJRT_Error* client_addr_devices(PJRT_Client_AddressableDevices_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_AddressableDevices_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Client_AddressableDevices_Args size");
    }
    auto* c = reinterpret_cast<ClientObj*>(a->client);
    a->addressable_devices     = c->dev_ptrs;
    a->num_addressable_devices = 1;
    return nullptr;
}

PJRT_Error* dev_get_desc(PJRT_Device_GetDescription_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Device_GetDescription_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Device_GetDescription_Args size");
    }
    auto* d = reinterpret_cast<DevObj*>(a->device);
    a->device_description = reinterpret_cast<PJRT_DeviceDescription*>(&d->desc);
    return nullptr;
}

PJRT_Error* dev_desc_kind(PJRT_DeviceDescription_Kind_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_DeviceDescription_Kind_Args size");
    }
    auto* dd = reinterpret_cast<DevDescObj*>(a->device_description);
    a->device_kind      = dd->kind.c_str();
    a->device_kind_size = dd->kind.size();
    return nullptr;
}

PJRT_Error* buffer_from_host(PJRT_Client_BufferFromHostBuffer_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad BufferFromHostBuffer_Args size");
    }
    auto* b = new BufferObj();
    b->tensor.dtype = a->type;
    b->tensor.dims.assign(a->dims, a->dims + a->num_dims);
    const size_t nbytes = b->tensor.numel() * b->tensor.elem_bytes();
    b->tensor.bytes.resize(nbytes);
    if (nbytes > 0 && a->data) std::memcpy(b->tensor.bytes.data(), a->data, nbytes);
    a->buffer                = reinterpret_cast<PJRT_Buffer*>(b);
    a->done_with_host_buffer = reinterpret_cast<PJRT_Event*>(new EventObj());
    if (g_state) {
        ++g_state->buffer_from_host_calls;
        ++g_state->active_hbm_buffers;
    }
    return nullptr;
}

PJRT_Error* client_compile(PJRT_Client_Compile_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Client_Compile_Args_STRUCT_SIZE) ||
        !a->program || !check_sz(a->program->struct_size, PJRT_Program_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Client_Compile_Args or Program size");
    }
    std::string fmt(a->program->format, a->program->format_size);
    std::string code(a->program->code, a->program->code_size);
    llmoo::tpu::StableHloValidationReport rep;
    auto prog = llmoo::tpu::compile_ref_stablehlo(code, &rep);
    if (g_state) {
        ++g_state->compile_calls;
        g_state->last_program_format = fmt;
        g_state->last_compile_options.assign(
            reinterpret_cast<const uint8_t*>(a->compile_options),
            reinterpret_cast<const uint8_t*>(a->compile_options) + a->compile_options_size);
        g_state->last_mlir_code  = code;
        g_state->last_validation = rep;
    }
    if (fmt != "mlir") {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "expected format='mlir', got '" + fmt + "'");
    }
    if (!prog || !rep.valid) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "StableHLO validation failed: " + rep.error);
    }
    auto* le = new LoadedExecObj();
    le->exec.prog        = std::move(prog);
    le->exec.num_outputs = rep.num_results;
    a->executable = reinterpret_cast<PJRT_LoadedExecutable*>(le);
    return nullptr;
}

PJRT_Error* exec_num_outputs(PJRT_Executable_NumOutputs_Args* a) {
    a->num_outputs = reinterpret_cast<ExecObj*>(a->executable)->num_outputs;
    return nullptr;
}

PJRT_Error* loaded_exec_destroy(PJRT_LoadedExecutable_Destroy_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad LoadedExecutable_Destroy_Args size");
    }
    if (g_state) ++g_state->exec_destroy_calls;
    delete reinterpret_cast<LoadedExecObj*>(a->executable);
    return nullptr;
}

PJRT_Error* loaded_exec_get_exec(PJRT_LoadedExecutable_GetExecutable_Args* a) {
    a->executable = reinterpret_cast<PJRT_Executable*>(&reinterpret_cast<LoadedExecObj*>(a->loaded_executable)->exec);
    return nullptr;
}

PJRT_Error* loaded_exec_execute(PJRT_LoadedExecutable_Execute_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad LoadedExecutable_Execute_Args size");
    }
    if (a->options && !check_sz(a->options->struct_size, PJRT_ExecuteOptions_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_ExecuteOptions size");
    }
    auto* le = reinterpret_cast<LoadedExecObj*>(a->executable);
    std::vector<const llmoo::tpu::RefTensor*> ins(a->num_args, nullptr);
    for (size_t i = 0; i < a->num_args; ++i) {
        ins[i] = &reinterpret_cast<BufferObj*>(a->argument_lists[0][i])->tensor;
    }
    std::vector<llmoo::tpu::RefTensor> outs;
    std::string err;
    if (!llmoo::tpu::execute_ref_stablehlo(*le->exec.prog, ins, outs, &err)) {
        return make_err(PJRT_Error_Code_INTERNAL, err);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
        auto* ob = new BufferObj();
        ob->tensor = std::move(outs[i]);
        a->output_lists[0][i] = reinterpret_cast<PJRT_Buffer*>(ob);
        if (g_state) ++g_state->active_hbm_buffers;
    }
    if (a->device_complete_events) {
        a->device_complete_events[0] = reinterpret_cast<PJRT_Event*>(new EventObj());
    }
    if (g_state) ++g_state->execute_calls;
    return nullptr;
}

PJRT_Error* buffer_destroy(PJRT_Buffer_Destroy_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Buffer_Destroy_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_Destroy_Args size");
    }
    if (a->buffer) {
        delete reinterpret_cast<BufferObj*>(a->buffer);
        if (g_state) {
            ++g_state->buffer_destroy_calls;
            --g_state->active_hbm_buffers;
        }
    }
    return nullptr;
}

PJRT_Error* buffer_elem_type(PJRT_Buffer_ElementType_Args* a) {
    a->type = reinterpret_cast<BufferObj*>(a->buffer)->tensor.dtype;
    return nullptr;
}

PJRT_Error* buffer_dims(PJRT_Buffer_Dimensions_Args* a) {
    auto* b = reinterpret_cast<BufferObj*>(a->buffer);
    a->dims     = b->tensor.dims.data();
    a->num_dims = b->tensor.dims.size();
    return nullptr;
}

PJRT_Error* buffer_on_device_size(PJRT_Buffer_OnDeviceSizeInBytes_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad OnDeviceSizeInBytes_Args size");
    }
    if (g_state) ++g_state->buffer_on_device_calls;
    a->on_device_size_in_bytes = reinterpret_cast<BufferObj*>(a->buffer)->tensor.bytes.size();
    return nullptr;
}

PJRT_Error* buffer_to_host(PJRT_Buffer_ToHostBuffer_Args* a) {
    if (!a || !check_sz(a->struct_size, PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE)) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad ToHostBuffer_Args size");
    }
    auto* b = reinterpret_cast<BufferObj*>(a->src);
    if (!a->dst) {
        a->dst_size = b->tensor.bytes.size();
        return nullptr;
    }
    if (a->dst_size < b->tensor.bytes.size()) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "dst_size smaller than HBM buffer");
    }
    if (!b->tensor.bytes.empty()) std::memcpy(a->dst, b->tensor.bytes.data(), b->tensor.bytes.size());
    a->event = reinterpret_cast<PJRT_Event*>(new EventObj());
    if (g_state) ++g_state->to_host_calls;
    return nullptr;
}

const PJRT_Api* GetPjrtApi() {
    static const PJRT_Api kTestApi = []() {
        PJRT_Api api{};
        api.struct_size                         = PJRT_Api_STRUCT_SIZE;
        api.pjrt_api_version.struct_size        = PJRT_Api_Version_STRUCT_SIZE;
        api.pjrt_api_version.major_version      = PJRT_API_MAJOR;
        api.pjrt_api_version.minor_version      = PJRT_API_MINOR;
        api.PJRT_Error_Destroy                  = &err_destroy;
        api.PJRT_Error_Message                  = &err_message;
        api.PJRT_Error_GetCode                  = &err_code;
        api.PJRT_Plugin_Initialize              = &plugin_init;
        api.PJRT_Event_Destroy                  = &event_destroy;
        api.PJRT_Event_IsReady                  = &event_is_ready;
        api.PJRT_Event_Error                    = &event_error;
        api.PJRT_Event_Await                    = &event_await;
        api.PJRT_Client_Create                  = &client_create;
        api.PJRT_Client_Destroy                 = &client_destroy;
        api.PJRT_Client_PlatformName            = &client_platform_name;
        api.PJRT_Client_Devices                 = &client_devices;
        api.PJRT_Client_AddressableDevices      = &client_addr_devices;
        api.PJRT_Client_Compile                 = &client_compile;
        api.PJRT_Client_BufferFromHostBuffer    = &buffer_from_host;
        api.PJRT_DeviceDescription_Kind         = &dev_desc_kind;
        api.PJRT_Device_GetDescription          = &dev_get_desc;
        api.PJRT_Executable_NumOutputs          = &exec_num_outputs;
        api.PJRT_LoadedExecutable_Destroy       = &loaded_exec_destroy;
        api.PJRT_LoadedExecutable_GetExecutable = &loaded_exec_get_exec;
        api.PJRT_LoadedExecutable_Execute       = &loaded_exec_execute;
        api.PJRT_Buffer_Destroy                 = &buffer_destroy;
        api.PJRT_Buffer_ElementType             = &buffer_elem_type;
        api.PJRT_Buffer_Dimensions              = &buffer_dims;
        api.PJRT_Buffer_OnDeviceSizeInBytes     = &buffer_on_device_size;
        api.PJRT_Buffer_ToHostBuffer            = &buffer_to_host;
        return api;
    }();
    return &kTestApi;
}

class ScopedPlugin {
public:
    explicit ScopedPlugin(std::string kind = "TPU v6e") {
        state.device_kind = std::move(kind);
        g_state           = &state;
        llmoo::tpu::register_inprocess_pjrt_api(GetPjrtApi());
    }
    ~ScopedPlugin() {
        llmoo::tpu::register_inprocess_pjrt_api(nullptr);
        g_state = nullptr;
    }
    PluginState state;
};

} // namespace test_pjrt

} // namespace

// ============================================================================
// Test 1: PJRT Handshake, Hardware Roofline Spec (TPU v6e / v5e / v4 / v3 / v2)
// ============================================================================
TEST(TpuBackendTest, PjrtHandshakeAndHardwareRooflineSpecs) {
    // 1. Verify TPU v6e via live PJRT_DeviceDescription_Kind
    {
        test_pjrt::ScopedPlugin plugin("TPU v6e");
        {
            llmoo::TpuBackend tpu;
            ASSERT_TRUE(tpu.is_ready());
            EXPECT_STREQ(tpu.name(), "TPU");
            EXPECT_EQ(tpu.platform_name(), "tpu");
            EXPECT_EQ(tpu.device_kind(), "TPU v6e");
            EXPECT_EQ(plugin.state.plugin_init_calls, 1);
            EXPECT_EQ(plugin.state.client_create_calls, 1);
            EXPECT_EQ(plugin.state.struct_size_failures, 0);

            auto hw = tpu.hardware_spec();
            EXPECT_EQ(hw.device_name, "TPU v6e");
            EXPECT_DOUBLE_EQ(hw.peak_bw_gbps, 1600.0);
            EXPECT_DOUBLE_EQ(hw.peak_compute_tflops, 918.0);
            EXPECT_GT(hw.sustained_bw_gbps, 1200.0);
        }
        EXPECT_EQ(plugin.state.client_destroy_calls, 1);
        EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
    }

    // 2. Verify TPU v5e & TPU v5 lite via live PJRT_DeviceDescription_Kind
    for (const char* kind : {"TPU v5e", "TPU v5 lite"}) {
        test_pjrt::ScopedPlugin plugin(kind);
        llmoo::TpuBackend tpu;
        ASSERT_TRUE(tpu.is_ready());
        auto hw = tpu.hardware_spec();
        EXPECT_DOUBLE_EQ(hw.peak_bw_gbps, 819.0) << kind;
        EXPECT_DOUBLE_EQ(hw.peak_compute_tflops, 197.0) << kind;
    }

    // 3. Verify TPU v4 / v3 / v2 hardware roofline helpers + compute_physical_wall()
    {
        auto v4 = llmoo::tpu::hardware_spec_for_tpu_kind("TPU v4");
        EXPECT_DOUBLE_EQ(v4.peak_bw_gbps, 1200.0);
        EXPECT_DOUBLE_EQ(v4.peak_compute_tflops, 275.0);

        auto v3 = llmoo::tpu::hardware_spec_for_tpu_kind("TPU v3");
        EXPECT_DOUBLE_EQ(v3.peak_bw_gbps, 600.0);
        EXPECT_DOUBLE_EQ(v3.peak_compute_tflops, 123.0);

        auto v2 = llmoo::tpu::hardware_spec_for_tpu_kind("TPU v2");
        EXPECT_DOUBLE_EQ(v2.peak_bw_gbps, 600.0);
        EXPECT_DOUBLE_EQ(v2.peak_compute_tflops, 45.0);

        // Compute Roofline physical wall on a 1-layer Llama model comparing v6e vs v5e
        test_pjrt::ScopedPlugin plugin("TPU v6e");
        llmoo::TpuBackend tpu;
        llmoo::ModelConfig cfg;
        cfg.arch = "llama";
        cfg.set("n_embd", 64);
        cfg.set("n_ff", 128);
        cfg.set("n_layer", 2);
        cfg.set("n_head", 4);
        cfg.set("n_head_kv", 2);
        cfg.set("head_dim", 16);
        cfg.set("n_vocab", 256);
        cfg.set("n_ctx", 128);
        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("llama", cfg, specs, &err)) << err;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(tpu.init_empty(cfg, specs, 7, shapes));
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("llama", cfg, shapes, ir));
        llmoo::CompiledIR comp;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, tpu.capabilities(), comp, &err)) << err;

        auto rf_v6e = llmoo::compute_physical_wall(comp, cfg, shapes, tpu.hardware_spec(), 128, 64);
        auto rf_v5e = llmoo::compute_physical_wall(comp, cfg, shapes, llmoo::tpu::hardware_spec_for_tpu_kind("TPU v5e"), 128, 64);
        EXPECT_GT(rf_v6e.decode_bw_wall_tps, rf_v5e.decode_bw_wall_tps);
        EXPECT_GT(rf_v6e.prefill_roofline_tps, rf_v5e.prefill_roofline_tps);
        EXPECT_GT(rf_v6e.flops_per_tok, 0.0);
    }
}

// ============================================================================
// Test 2: MLP Forward + train_step + train_step_mse + train_step_tokens
// ============================================================================
TEST(TpuBackendTest, MlpForwardAndWholeGraphTrainingConvergence) {
    test_pjrt::ScopedPlugin plugin("TPU v6e");
    {
        llmoo::TpuBackend tpu;
        ASSERT_TRUE(tpu.is_ready());

        // 2a. Synthetic 4-class MLP forward + AdamW train_step loss decrease
        llmoo::ModelConfig cfg;
        cfg.arch = "mnist_mlp";
        cfg.set("in_dim", 8);
        cfg.set("hidden1", 24);
        cfg.set("hidden2", 16);
        cfg.set("n_cls", 4);

        std::vector<llmoo::ParamSpec> params = {
            {"fc1.weight", {8, 24},  llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"fc1.bias",   {24},     llmoo::DType::F32, llmoo::InitType::Zeros},
            {"fc2.weight", {24, 16}, llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"fc2.bias",   {16},     llmoo::DType::F32, llmoo::InitType::Zeros},
            {"fc3.weight", {16, 4},  llmoo::DType::F32, llmoo::InitType::HeNormal},
            {"fc3.bias",   {4},      llmoo::DType::F32, llmoo::InitType::Zeros},
        };
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(tpu.init_empty(cfg, params, 42, shapes));
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("mnist_mlp", cfg, shapes, ir));
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, tpu.capabilities(), comp, &err)) << err;

        const int B = 32;
        std::mt19937 rng(123);
        std::normal_distribution<float> noise(0.0f, 0.15f);
        std::vector<float>   xs(static_cast<size_t>(B * 8), 0.0f);
        std::vector<int32_t> ys(static_cast<size_t>(B), 0);
        for (int i = 0; i < B; ++i) {
            int cls = i % 4;
            ys[static_cast<size_t>(i)] = cls;
            for (int j = 0; j < 8; ++j) xs[static_cast<size_t>(i * 8 + j)] = noise(rng);
            xs[static_cast<size_t>(i * 8 + cls * 2)]     += 2.5f;
            xs[static_cast<size_t>(i * 8 + cls * 2 + 1)] -= 2.5f;
        }

        std::vector<float> logits;
        ASSERT_TRUE(tpu.forward_batch(comp, xs, B, logits));
        ASSERT_EQ(logits.size(), static_cast<size_t>(B * 4));
        EXPECT_EQ(plugin.state.last_program_format, "mlir");
        EXPECT_EQ(plugin.state.last_compile_options, llmoo::tpu::build_compile_options_proto(1, 1));
        EXPECT_TRUE(plugin.state.last_validation.valid) << plugin.state.last_validation.error;
        EXPECT_EQ(plugin.state.last_validation.module_name, "llmoo_tpu");
        EXPECT_EQ(plugin.state.last_validation.entry_func, "main");
        EXPECT_GE(plugin.state.last_validation.dot_general_count, 3u);

        llmoo::TrainConfig tcfg;
        tcfg.lr           = 1.5e-2f;
        tcfg.weight_decay = 1e-4f;
        tcfg.optimizer    = llmoo::OptimizerType::AdamW;

        const int compiles_before = plugin.state.compile_calls;
        llmoo::TrainMetrics m0{}, mN{};
        for (int step = 0; step < 30; ++step) {
            llmoo::TrainMetrics m{};
            ASSERT_TRUE(tpu.train_step(comp, xs, ys, B, tcfg, m));
            ASSERT_TRUE(std::isfinite(m.loss));
            if (step == 0) m0 = m;
            mN = m;
        }
        // Training executable must compile ONCE and stay cached across all 30 steps!
        EXPECT_EQ(plugin.state.compile_calls - compiles_before, 1);
        EXPECT_LT(mN.loss, m0.loss * 0.25);
        EXPECT_GE(mN.accuracy, 0.95);
        EXPECT_EQ(plugin.state.struct_size_failures, 0);

        // 2b. MSE regression + SGD convergence
        {
            llmoo::ModelConfig mcfg;
            mcfg.arch = "mse_net";
            mcfg.set("input_dim", 4);
            llmoo::GraphBuilder g("mse_net");
            g.inputs >> llmoo::linear("w1", "b1") >> llmoo::gelu() >> llmoo::linear("w2", "b2") >> g.logits;
            std::vector<llmoo::ParamSpec> ps = {
                {"w1", {4, 16}, llmoo::DType::F32, llmoo::InitType::HeNormal},
                {"b1", {16},    llmoo::DType::F32, llmoo::InitType::Zeros},
                {"w2", {16, 2}, llmoo::DType::F32, llmoo::InitType::XavierUniform},
                {"b2", {2},     llmoo::DType::F32, llmoo::InitType::Zeros},
            };
            llmoo::TensorShapeMap sh;
            ASSERT_TRUE(tpu.init_empty(mcfg, ps, 11, sh));
            llmoo::CompiledIR mcomp;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), mcfg, sh, tpu.capabilities(), mcomp, &err)) << err;

            std::vector<float> mx = {1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1};
            std::vector<float> my = {1, 0,        0, 1,        1, 0,        0, 1};
            llmoo::TrainConfig scfg;
            scfg.lr        = 0.12f;
            scfg.optimizer = llmoo::OptimizerType::SGD;
            llmoo::TrainMetrics s0{}, sN{};
            for (int step = 0; step < 35; ++step) {
                llmoo::TrainMetrics m{};
                ASSERT_TRUE(tpu.train_step_mse(mcomp, mx, my, 4, scfg, m, 2.0f));
                if (step == 0) s0 = m;
                sN = m;
            }
            EXPECT_LT(sN.loss, s0.loss * 0.10);
        }

        // 2c. Causal LM token-sequence training (`train_step_tokens`)
        {
            llmoo::ModelConfig lcfg;
            lcfg.arch = "llama";
            lcfg.set("n_embd", 24);
            lcfg.set("n_ff", 48);
            lcfg.set("n_layer", 2);
            lcfg.set("n_head", 4);
            lcfg.set("n_head_kv", 2);
            lcfg.set("head_dim", 6);
            lcfg.set("n_vocab", 12);
            lcfg.set("n_ctx", 32);

            std::vector<llmoo::ParamSpec> lspecs;
            ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("llama", lcfg, lspecs, &err)) << err;
            llmoo::TensorShapeMap lshapes;
            ASSERT_TRUE(tpu.init_empty(lcfg, lspecs, 99, lshapes));
            llmoo::ModelIR lir;
            ASSERT_TRUE(llmoo::ArchRegistry::instance().build("llama", lcfg, lshapes, lir));
            llmoo::CompiledIR lcomp;
            ASSERT_TRUE(llmoo::compile_ir(lir, lcfg, lshapes, tpu.capabilities(), lcomp, &err)) << err;
            ASSERT_TRUE(tpu.init_caches(lcomp));

            const std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
            const std::vector<int32_t> tgts = {2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1};
            llmoo::TrainConfig lm_cfg;
            lm_cfg.lr           = 2e-2f;
            lm_cfg.weight_decay = 1e-4f;
            lm_cfg.optimizer    = llmoo::OptimizerType::AdamW;

            llmoo::TrainMetrics l0{}, lN{};
            for (int step = 0; step < 30; ++step) {
                llmoo::TrainMetrics m{};
                ASSERT_TRUE(tpu.train_step_tokens(lcomp, toks, tgts, lm_cfg, m, 1.0f));
                ASSERT_TRUE(std::isfinite(m.loss));
                if (step == 0) l0 = m;
                lN = m;
            }
            EXPECT_LT(lN.loss, l0.loss * 0.25);
            EXPECT_GE(lN.accuracy, 0.90);
        }
    }
    EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
}

// ============================================================================
// Test 3: Llama2C (stories260K.bin) Prefill + Multi-Step Decode with Append KV
// ============================================================================
TEST(TpuBackendTest, Llama2cPrefillDecodeAppendKvAndExecCaching) {
    const std::string bin_path = asset_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(std::filesystem::exists(bin_path)) << "Missing " << bin_path;

    test_pjrt::ScopedPlugin plugin("TPU v6e");
    {
        llmoo::Model model;
        ASSERT_TRUE(model.init(bin_path.c_str(), 128));
        EXPECT_STREQ(model.backend_name(), "TPU");

        const std::vector<int32_t> prompt_ids = model.encode(llmoo::String("Once upon a time"));
        ASSERT_GE(prompt_ids.size(), 3u);

        // 1. Full prefill in 1 shot
        model.reset_caches();
        std::vector<float> prefill_logits;
        ASSERT_TRUE(model.forward_tokens(prompt_ids, 0, prefill_logits));
        ASSERT_EQ(prefill_logits.size(), 512u);

        // Validate StableHLO MLIR emitted for real Llama2C graph
        EXPECT_TRUE(plugin.state.last_validation.valid) << plugin.state.last_validation.error;
        EXPECT_EQ(plugin.state.last_validation.module_name, "llmoo_tpu");
        EXPECT_EQ(plugin.state.last_validation.entry_func, "main");
        EXPECT_GT(plugin.state.last_validation.dot_general_count, 10u);
        EXPECT_GT(plugin.state.last_validation.rsqrt_count, 5u);
        EXPECT_GT(plugin.state.last_validation.dynamic_update_slice_count, 5u);
        EXPECT_GT(plugin.state.last_validation.reduce_count, 10u);

        // 2. Token-by-token incremental decode with Append KV cache must match prefill!
        model.reset_caches();
        std::vector<float> step_logits;
        const int compiles_before_decode = plugin.state.compile_calls;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            ASSERT_TRUE(model.forward_tokens({prompt_ids[i]}, static_cast<int>(i), step_logits));
        }
        // Only ONE compile for seq_len=1 across all incremental decode positions!
        EXPECT_EQ(plugin.state.compile_calls - compiles_before_decode, 1);

        ASSERT_EQ(step_logits.size(), prefill_logits.size());
        for (size_t i = 0; i < prefill_logits.size(); ++i) {
            EXPECT_NEAR(step_logits[i], prefill_logits[i], 1e-4f) << "logit[" << i << "]";
        }

        // 3. Verify execute_greedy matches execute argmax bit-for-bit
        int32_t expected_tok = static_cast<int32_t>(
            std::max_element(prefill_logits.begin(), prefill_logits.end()) - prefill_logits.begin());
        model.reset_caches();
        int32_t greedy_tok = -1;
        ASSERT_TRUE(model.forward_tokens_greedy(prompt_ids, 0, greedy_tok));
        EXPECT_EQ(greedy_tok, expected_tok);

        // 4. Full story generation sanity on TPU PJRT
        model.set_generation_params(0.0f, 40);
        llmoo::String out;
        model.generate(llmoo::String("Once upon a time"), out);
        std::string story = out.c_str();
        EXPECT_NE(story.find("Lily"), std::string::npos) << "Unexpected TPU story: " << story;
        EXPECT_EQ(plugin.state.struct_size_failures, 0);
    }
    EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
}

// ============================================================================
// Test 4: Ring + Set HBM Caches via stablehlo.dynamic_update_slice
// ============================================================================
TEST(TpuBackendTest, RingAndSetCachesNumericalParity) {
    test_pjrt::ScopedPlugin plugin("TPU v6e");
    {
        llmoo::TpuBackend tpu;
        ASSERT_TRUE(tpu.is_ready());

        // 4a. Ring cache of capacity 4 overwritten across 6 token steps (wrap-around!)
        {
            llmoo::ModelConfig cfg;
            cfg.arch = "ring_test";
            cfg.set("n_embd", 4);
            cfg.set("n_vocab", 8);
            cfg.set("n_ctx", 16);

            std::vector<float> emb(8 * 4, 0.0f);
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 4; ++c) emb[static_cast<size_t>(r * 4 + c)] = static_cast<float>(r * 10 + c + 1);
            }
            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(cfg, {{"emb.weight", {4, 8}, llmoo::DType::F32, emb.data(), emb.size() * 4}}, shapes));

            llmoo::GraphBuilder g("ring_test");
            auto rc = g.cached_var("ring_buf", /*max_len=*/4, llmoo::DType::F32);
            // Write token embedding into ring cache (len=4), then mean_pool across all 4 ring slots!
            g.tokens >> llmoo::embedding("emb.weight") >> llmoo::cache_ring(rc, 4) >> llmoo::mean_pool() >> g.logits;

            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;
            ASSERT_TRUE(tpu.init_caches(comp));

            // Feed 6 single tokens at n_past = 0..5 -> ring slots hold tokens {4, 5, 2, 3}!
            std::vector<float> out;
            for (int t = 0; t < 6; ++t) {
                ASSERT_TRUE(tpu.execute(comp, {t}, t, out));
            }
            EXPECT_GT(plugin.state.last_validation.dynamic_update_slice_count, 0u);
            ASSERT_EQ(out.size(), 4u);
            // Ring slots after steps 0,1,2,3,4,5 contain rows {4, 5, 2, 3} -> average row index = (4+5+2+3)/4 = 3.5
            for (int c = 0; c < 4; ++c) {
                float expected = (emb[4 * 4 + c] + emb[5 * 4 + c] + emb[2 * 4 + c] + emb[3 * 4 + c]) / 4.0f;
                EXPECT_NEAR(out[static_cast<size_t>(c)], expected, 1e-4f) << "ring col=" << c;
            }
        }

        // 4b. Set cache overwritten cleanly on each step + supports_prefix_truncate() == false
        {
            llmoo::ModelConfig cfg;
            cfg.arch = "set_test";
            cfg.set("n_embd", 4);
            cfg.set("n_vocab", 6);
            cfg.set("n_ctx", 8);

            std::vector<float> emb(6 * 4, 0.0f);
            for (size_t i = 0; i < emb.size(); ++i) emb[i] = static_cast<float>(i + 1) * 0.25f;
            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(cfg, {{"emb.weight", {4, 6}, llmoo::DType::F32, emb.data(), emb.size() * 4}}, shapes));

            llmoo::GraphBuilder g("set_test");
            auto sc = g.cached_var("ssm_state", /*max_len=*/2, llmoo::DType::F32);
            g.tokens >> llmoo::embedding("emb.weight") >> llmoo::cache_set(sc) >> g.logits;

            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;
            ASSERT_TRUE(tpu.init_caches(comp));
            EXPECT_FALSE(tpu.supports_prefix_truncate());

            std::vector<float> out1, out2;
            ASSERT_TRUE(tpu.execute(comp, {1, 3}, 0, out1));
            ASSERT_TRUE(tpu.execute(comp, {5}, 2, out2));
            EXPECT_GT(plugin.state.last_validation.dynamic_update_slice_count, 0u);
            ASSERT_EQ(out1.size(), 4u);
            ASSERT_EQ(out2.size(), 4u);
            for (int c = 0; c < 4; ++c) {
                EXPECT_NEAR(out1[static_cast<size_t>(c)], emb[3 * 4 + c], 1e-5f);
                EXPECT_NEAR(out2[static_cast<size_t>(c)], emb[5 * 4 + c], 1e-5f);
            }
        }
    }
    EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
}

// ============================================================================
// Test 5: Custom RMSNorm Block Folding (`arch/blocks/rmsnorm_block.oom`)
// ============================================================================
TEST(TpuBackendTest, CustomRmsNormBlockFoldingAndStableHloParity) {
    test_pjrt::ScopedPlugin plugin("TPU v6e");
    {
        const std::string oom_src = R"oom(
@arch("tpu_custom_rms")
import "blocks/rmsnorm_block.oom" as custom_rms;

fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 16);
    weight norm_w("norm.weight"): f32[n_embd] init(ones);
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    return x >> custom_rms();
}
)oom";

        llmoo::ModelConfig cfg;
        cfg.arch = "tpu_custom_rms";
        cfg.set("n_embd", 16);
        cfg.set("input_dim", 16);
        cfg.set("rms_eps", 1e-5f);

        std::vector<float> norm_w(16), inp(3 * 16);
        for (int i = 0; i < 16; ++i) norm_w[static_cast<size_t>(i)] = 0.75f + 0.05f * static_cast<float>(i);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = std::sin(static_cast<float>(i + 1) * 0.41f) * 2.0f;

        llmoo::TpuBackend tpu;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(tpu.load_raw_tensors(cfg, {{"norm.weight", {16}, llmoo::DType::F32, norm_w.data(), norm_w.size() * 4}}, shapes));

        llmoo::ModelIR custom_ir;
        std::string err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(oom_src, cfg, shapes, custom_ir, &err, asset_path("arch"))) << err;

        llmoo::CompiledIR custom_comp;
        ASSERT_TRUE(llmoo::compile_ir(custom_ir, cfg, shapes, tpu.capabilities(), custom_comp, &err)) << err;
        EXPECT_FALSE(custom_comp.folded_custom_blocks.empty()) << "Expected algebraic RMSNorm block folding!";

        std::vector<float> custom_out;
        ASSERT_TRUE(tpu.forward_batch(custom_comp, inp, 3, custom_out));
        EXPECT_TRUE(plugin.state.last_validation.valid);
        EXPECT_GT(plugin.state.last_validation.rsqrt_count, 0u);
        EXPECT_GT(plugin.state.last_validation.reduce_count, 0u);

        // Compare against native RMS_NORM
        llmoo::GraphBuilder g("native_rms");
        llmoo::OpAttr ra;
        ra.eps = 1e-5f;
        g.inputs >> llmoo::rmsnorm("norm.weight", ra) >> g.logits;
        llmoo::CompiledIR native_comp;
        ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), native_comp, &err)) << err;
        std::vector<float> native_out;
        ASSERT_TRUE(tpu.forward_batch(native_comp, inp, 3, native_out));

        ASSERT_EQ(custom_out.size(), native_out.size());
        for (size_t i = 0; i < custom_out.size(); ++i) {
            EXPECT_NEAR(custom_out[i], native_out[i], 1e-5f) << "idx=" << i;
        }
    }
    EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
}

// ============================================================================
// Test 6: Q8_0 / Q4_0 Weight Upload -> TPU-Native BF16 HBM PJRT_Buffers
// ============================================================================
TEST(TpuBackendTest, QuantizedQ8AndQ4WeightUploadToBf16Hbm) {
    test_pjrt::ScopedPlugin plugin("TPU v6e");
    {
        const int K = 64, N = 16, M = 3;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(static_cast<size_t>(M * K));
        std::vector<float> w_f32(static_cast<size_t>(N * K));
        for (float& v : x) v = dist(rng);
        for (float& v : w_f32) v = dist(rng);

        auto verify_quant = [&](llmoo::DType dt, const std::vector<uint8_t>& raw, float tol) {
            llmoo::TpuBackend tpu;
            llmoo::ModelConfig cfg;
            cfg.arch = "tpu_quant";
            cfg.set("input_dim", K);
            cfg.set("n_embd", K);
            cfg.set("n_vocab", N);

            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(cfg, {{"w.weight", {K, N}, dt, raw.data(), raw.size()}}, shapes));

            // Quantized 2D weights dequantize once on load into TPU-native BF16 HBM PJRT_Buffer!
            EXPECT_EQ(tpu.weight_buffer_type("w.weight"), PJRT_Buffer_Type_BF16);
            EXPECT_EQ(tpu.weight_buffer_device_bytes("w.weight"), static_cast<size_t>(N * K * 2));
            EXPECT_GT(plugin.state.buffer_on_device_calls, 0);

            // Decode exact dequantized reference via llmoo::io::decode_tensor_f32
            llmoo::io::RawTensorData rtd{"w.weight", {K, N}, dt, raw};
            std::vector<float> ref_w;
            ASSERT_TRUE(llmoo::io::decode_tensor_f32(rtd, ref_w));

            llmoo::GraphBuilder g("q_lin");
            g.inputs >> llmoo::linear("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;

            std::vector<float> out;
            ASSERT_TRUE(tpu.forward_batch(comp, x, M, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(M * N));
            // Verify BF16 TPU MXU dot_general was emitted in StableHLO MLIR
            EXPECT_NE(plugin.state.last_mlir_code.find("xbf16>"), std::string::npos);
            EXPECT_GT(plugin.state.last_validation.dot_general_count, 0u);

            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) ref += x[static_cast<size_t>(m * K + k)] * ref_w[static_cast<size_t>(n * K + k)];
                    EXPECT_NEAR(out[static_cast<size_t>(m * N + n)], ref, tol)
                        << "dtype=" << llmoo::dtype_name(dt) << " m=" << m << " n=" << n;
                }
            }

            // Also verify export_weights_f32 round-trip from BF16 HBM
            std::vector<llmoo::io::ExportTensorF32> exported;
            ASSERT_TRUE(tpu.export_weights_f32(exported));
            ASSERT_EQ(exported.size(), 1u);
            ASSERT_EQ(exported[0].data.size(), ref_w.size());
            EXPECT_NEAR(exported[0].data[17], ref_w[17], 2e-2f);
        };

        verify_quant(llmoo::DType::Q8_0, quantize_q8_0(w_f32), 0.12f);
        verify_quant(llmoo::DType::Q4_0, quantize_q4_0(w_f32), 0.15f);
    }
    EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
}

// ============================================================================
// Test 7: Fused stablehlo.while Decode + tf.aliasing_output + On-Device Q8_0 S8
//         + Gemma 3 Ring Causal Wrap-Around Attention
// ============================================================================
TEST(TpuBackendTest, FusedWhileDecodeAliasingOnDeviceQ8AndRingCausal) {
    const std::string bin_path = asset_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(std::filesystem::exists(bin_path)) << "Missing " << bin_path;

    // 7a. Fused `stablehlo.while` multi-step decode + `{tf.aliasing_output}` KV donation
    {
        test_pjrt::ScopedPlugin plugin("TPU v5e");
        {
            llmoo::Model model;
            ASSERT_TRUE(model.init(bin_path.c_str(), 128));
            const std::vector<int32_t> prompt_ids = model.encode(llmoo::String("Once upon a time"));
            ASSERT_GE(prompt_ids.size(), 3u);

            // Reference token-by-token via `forward_tokens`
            model.reset_caches();
            std::vector<float> logits;
            ASSERT_TRUE(model.forward_tokens(prompt_ids, 0, logits));
            int32_t first_tok = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::vector<int32_t> ref_tokens;
            int32_t cur = first_tok;
            for (int s = 0; s < 16; ++s) {
                ASSERT_TRUE(model.forward_tokens({cur}, static_cast<int>(prompt_ids.size()) + s, logits));
                cur = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                ref_tokens.push_back(cur);
            }

            // Fused `stablehlo.while` via `decode_greedy_steps`
            model.reset_caches();
            int32_t greedy_first = -1;
            ASSERT_TRUE(model.forward_tokens_greedy(prompt_ids, 0, greedy_first));
            EXPECT_EQ(greedy_first, first_tok);
            EXPECT_GE(plugin.state.last_validation.aliasing_output_count, 10u);

            const int execs_before = plugin.state.execute_calls;
            std::vector<int32_t> fused_tokens;
            ASSERT_TRUE(model.decode_greedy_steps(greedy_first, static_cast<int>(prompt_ids.size()),
                                                  16, /*stop_on_eos=*/false, fused_tokens));
            // ALL 16 decode steps execute in ONE single PJRT_LoadedExecutable_Execute call!
            EXPECT_EQ(plugin.state.execute_calls - execs_before, 1);
            EXPECT_GE(plugin.state.last_validation.while_count, 1u);
            EXPECT_GE(plugin.state.last_validation.aliasing_output_count, 10u);
            EXPECT_EQ(fused_tokens, ref_tokens);
            EXPECT_EQ(plugin.state.struct_size_failures, 0);
        }
        EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
    }

    // 7b. On-device Q8_0 (S8 weights + BF16 block scales) linear + embedding + export parity
    {
        setenv("LLMOO_TPU_Q8", "1", 1);
        test_pjrt::ScopedPlugin plugin("TPU v5e");
        {
            const int K = 64, N = 16, M = 3;
            std::mt19937 rng(2026);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> x(static_cast<size_t>(M * K));
            std::vector<float> w_f32(static_cast<size_t>(N * K));
            for (float& v : x) v = dist(rng);
            for (float& v : w_f32) v = dist(rng);
            const auto raw_q8 = quantize_q8_0(w_f32);

            llmoo::TpuBackend tpu;
            llmoo::ModelConfig cfg;
            cfg.arch = "tpu_q8_on_device";
            cfg.set("input_dim", K);
            cfg.set("n_embd", K);
            cfg.set("n_vocab", N);

            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(cfg, {{"w.weight", {K, N}, llmoo::DType::Q8_0, raw_q8.data(), raw_q8.size()}}, shapes));
            EXPECT_EQ(tpu.weight_buffer_type("w.weight"), PJRT_Buffer_Type_S8);
            EXPECT_EQ(tpu.weight_buffer_device_bytes("w.weight"),
                      static_cast<size_t>(N * K + (N * (K / 32)) * 2));

            llmoo::io::RawTensorData rtd{"w.weight", {K, N}, llmoo::DType::Q8_0, raw_q8};
            std::vector<float> ref_w;
            ASSERT_TRUE(llmoo::io::decode_tensor_f32(rtd, ref_w));

            llmoo::GraphBuilder g("q8_s8_lin");
            g.inputs >> llmoo::linear("w.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;

            std::vector<float> out;
            ASSERT_TRUE(tpu.forward_batch(comp, x, M, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(M * N));
            EXPECT_NE(plugin.state.last_mlir_code.find("xi8>"), std::string::npos);

            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) ref += x[static_cast<size_t>(m * K + k)] * ref_w[static_cast<size_t>(n * K + k)];
                    EXPECT_NEAR(out[static_cast<size_t>(m * N + n)], ref, 0.15f);
                }
            }

            std::vector<llmoo::io::ExportTensorF32> exported;
            ASSERT_TRUE(tpu.export_weights_f32(exported));
            ASSERT_EQ(exported.size(), 1u);
            EXPECT_NEAR(exported[0].data[19], ref_w[19], 2e-2f);
            // Verify TPU 8x128 tile-optimal transposed layout: S8 [K, N] & contracting_dims = [1] x [0]
            EXPECT_NE(plugin.state.last_mlir_code.find("tensor<64x16xi8>"), std::string::npos);
            EXPECT_NE(plugin.state.last_mlir_code.find("contracting_dims = [1] x [0]"), std::string::npos);
        }

        // 7c. Tied transposed Q8_0 embedding column-gather + output matmul parity
        {
            const int D = 64, V = 16;
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> emb_f32(static_cast<size_t>(V * D));
            for (float& v : emb_f32) v = dist(rng);
            const auto raw_q8 = quantize_q8_0(emb_f32);

            llmoo::TpuBackend tpu;
            llmoo::ModelConfig cfg;
            cfg.arch = "tpu_q8_tied";
            cfg.set("n_embd", D);
            cfg.set("n_vocab", V);

            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(
                cfg, {{"token_embd.weight", {D, V}, llmoo::DType::Q8_0, raw_q8.data(), raw_q8.size()}}, shapes));

            llmoo::io::RawTensorData rtd{"token_embd.weight", {D, V}, llmoo::DType::Q8_0, raw_q8};
            std::vector<float> ref_emb;
            ASSERT_TRUE(llmoo::io::decode_tensor_f32(rtd, ref_emb));

            llmoo::GraphBuilder g("q8_tied_emb");
            g.tokens >> llmoo::embedding("token_embd.weight") >> llmoo::linear("output.weight") >> g.logits;
            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;

            std::vector<float> out;
            ASSERT_TRUE(tpu.execute(comp, {3, 11}, 0, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(V));
            EXPECT_NE(plugin.state.last_mlir_code.find("start_index_map = [1]"), std::string::npos);
            for (int v = 0; v < V; ++v) {
                float ref = 0.0f;
                for (int d = 0; d < D; ++d) {
                    ref += ref_emb[static_cast<size_t>(11 * D + d)] * ref_emb[static_cast<size_t>(v * D + d)];
                }
                EXPECT_NEAR(out[static_cast<size_t>(v)], ref, 0.25f) << "v=" << v;
            }
        }
        unsetenv("LLMOO_TPU_Q8");
        EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
    }

    // 7d. Gemma 3 Ring/SWA causal wrap-around attention parity (prefill vs incremental step-by-step)
    {
        test_pjrt::ScopedPlugin plugin("TPU v5e");
        {
            const int D = 8, V = 12, W = 4;
            std::mt19937 rng(9001);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<float> emb(static_cast<size_t>(V * D));
            std::vector<float> wq(static_cast<size_t>(D * D));
            std::vector<float> wk(static_cast<size_t>(D * D));
            std::vector<float> wv(static_cast<size_t>(D * D));
            for (float& v : emb) v = dist(rng);
            for (float& v : wq)  v = dist(rng);
            for (float& v : wk)  v = dist(rng);
            for (float& v : wv)  v = dist(rng);

            llmoo::TpuBackend tpu;
            llmoo::ModelConfig cfg;
            cfg.arch = "ring_swa_test";
            cfg.set("n_embd", D);
            cfg.set("n_vocab", V);
            cfg.set("n_head", 2);
            cfg.set("n_head_kv", 2);
            cfg.set("head_dim", 4);

            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(tpu.load_raw_tensors(cfg, {
                {"emb.weight", {D, V}, llmoo::DType::F32, emb.data(), emb.size() * 4},
                {"wq.weight",  {D, D}, llmoo::DType::F32, wq.data(),  wq.size() * 4},
                {"wk.weight",  {D, D}, llmoo::DType::F32, wk.data(),  wk.size() * 4},
                {"wv.weight",  {D, D}, llmoo::DType::F32, wv.data(),  wv.size() * 4},
            }, shapes));

            llmoo::GraphBuilder g("ring_swa_test");
            auto kc = g.cached_var("k_swa", W, llmoo::DType::F32);
            auto vc = g.cached_var("v_swa", W, llmoo::DType::F32);
            auto h  = g.tokens >> llmoo::embedding("emb.weight");
            auto q  = h >> llmoo::linear("wq.weight");
            auto k  = h >> llmoo::linear("wk.weight") >> llmoo::cache_ring(kc, W);
            auto v  = h >> llmoo::linear("wv.weight") >> llmoo::cache_ring(vc, W);
            llmoo::OpAttr aa;
            aa.n_head = 2; aa.n_head_kv = 2; aa.head_dim = 4; aa.ring_len = W;
            q >> llmoo::gqa_attention(k, v, aa) >> g.logits;

            llmoo::CompiledIR comp;
            std::string err;
            ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, tpu.capabilities(), comp, &err)) << err;
            ASSERT_TRUE(tpu.init_caches(comp));

            // Run 6 tokens (> ring size W=4) in two ways:
            //  (A) prefill 3 tokens + decode 3 tokens
            //  (B) incremental 1 token at a time for all 6 tokens
            const std::vector<int32_t> seq = {1, 4, 7, 2, 9, 5};
            std::vector<float> out_a, out_b;
            tpu.reset_caches();
            ASSERT_TRUE(tpu.execute(comp, {seq[0], seq[1], seq[2]}, 0, out_a));
            for (int t = 3; t < 6; ++t) ASSERT_TRUE(tpu.execute(comp, {seq[static_cast<size_t>(t)]}, t, out_a));

            tpu.reset_caches();
            for (int t = 0; t < 6; ++t) ASSERT_TRUE(tpu.execute(comp, {seq[static_cast<size_t>(t)]}, t, out_b));

            ASSERT_EQ(out_a.size(), static_cast<size_t>(D));
            ASSERT_EQ(out_b.size(), static_cast<size_t>(D));
            for (int d = 0; d < D; ++d) {
                EXPECT_NEAR(out_a[static_cast<size_t>(d)], out_b[static_cast<size_t>(d)], 1e-4f) << "d=" << d;
            }
        }
        EXPECT_EQ(plugin.state.active_hbm_buffers, 0);
    }
}
