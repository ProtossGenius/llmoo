#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/plugin_abi.hpp"

#include <memory>
#include <string>
#include <vector>

namespace llmoo {

// ============================================================================
// Dynamic & Static Backend Plugin Loader API
// ============================================================================

// Register a statically-linked plugin vtable (used on EMSCRIPTEN or custom host embeddings).
void register_static_backend_plugin(const llmoo_backend_plugin_v1* vtable,
                                    const std::string&             library_path = "<static>");

// Append an extra directory (or explicit plugin library file) to the dynamic plugin search path.
void add_backend_plugin_search_dir(const std::string& path);

// Clear cached discovery results so the next list_backend_plugins()/create_backend() re-scans
// $LLMOO_PLUGIN_PATH and standard directories (loaded DSO handles stay resident safely).
void reset_backend_plugin_cache();

// Return the ordered list of search directories inspected by the dynamic plugin loader.
std::vector<std::string> get_backend_plugin_search_dirs();

// Wrap an already-resolved C99 plugin vtable directly in a PluginBackendAdapter.
std::unique_ptr<Backend> create_backend_from_plugin_vtable(const llmoo_backend_plugin_v1* vtable,
                                                           const std::string&             options_json = "");

// Load a single explicit plugin shared library (.dylib/.so) by path and instantiate a Backend.
std::unique_ptr<Backend> load_backend_plugin_from_path(const std::string& library_path,
                                                       const std::string& options_json = "");

} // namespace llmoo
