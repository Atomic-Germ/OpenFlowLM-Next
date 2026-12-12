/// Synchronized access to the chat engine's residency for unqueued readers.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace oflm::server {

template <typename Engine>
void replace_chat_engine(std::mutex& mutex, std::unique_ptr<Engine>& engine,
                         std::unique_ptr<Engine> replacement) {
    std::lock_guard<std::mutex> lock(mutex);
    engine = std::move(replacement);
}

template <typename Engine>
bool evict_chat_for_image(std::mutex& mutex, std::unique_ptr<Engine>& engine,
                          bool image_resident) {
    std::lock_guard<std::mutex> lock(mutex);
    if (image_resident || !engine) return false;
    engine.reset();
    return true;
}

template <typename Engine>
std::string resident_chat_tag(std::mutex& mutex, const std::unique_ptr<Engine>& engine,
                              const std::string& selected_tag) {
    std::lock_guard<std::mutex> lock(mutex);
    return engine ? selected_tag : std::string{};
}

} // namespace oflm::server
