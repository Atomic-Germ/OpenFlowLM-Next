// Read-only counterpart of XRT's AIE2 tile report. Run under the benchmark's
// cooperative lock, while its unchanged control owns the device. This uses a
// private XRT interface: the headers and loaded coreutil must be the same build.
#include "core/common/info_aie2.h"
#include <xrt/xrt_device.h>
#include <boost/property_tree/json_parser.hpp>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    using namespace std::chrono;
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: tile_status core|mem|shim count interval_ms");
        const std::string kind(argv[1]);
        const auto tile = kind == "core" ? aie2::aie_tile_type::core :
                          kind == "mem"  ? aie2::aie_tile_type::mem :
                          kind == "shim" ? aie2::aie_tile_type::shim :
                          throw std::invalid_argument("unknown tile type");
        const int count = std::stoi(argv[2]), interval = std::stoi(argv[3]);
        if (count < 1 || count > 1000 || interval < 5 || interval > 1000)
            throw std::invalid_argument("require 1..1000 samples, interval 5..1000 ms");
        const xrt::device device(0);
        for (int i = 0; i < count; ++i) {
            const auto begin = steady_clock::now();
            auto status = aie2::get_formated_tiles_info(device.get_handle().get(), tile);
            const auto end = steady_clock::now();
            if (status.empty())
                throw std::runtime_error("XRT returned no tile status");
            status.put("sample", i);
            status.put("host_begin_ns", duration_cast<nanoseconds>(begin.time_since_epoch()).count());
            status.put("host_end_ns", duration_cast<nanoseconds>(end.time_since_epoch()).count());
            boost::property_tree::write_json(std::cout, status, false);
            std::cout << '\n';
            if (i + 1 < count)
                std::this_thread::sleep_until(end + milliseconds(interval));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
