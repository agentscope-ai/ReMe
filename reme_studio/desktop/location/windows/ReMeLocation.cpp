#include <windows.h>
#include <winrt/Windows.Devices.Geolocation.h>
#include <winrt/Windows.Foundation.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

using namespace winrt::Windows::Devices::Geolocation;
using namespace std::chrono_literals;

namespace {
constexpr auto fetch_location = WM_APP + 1;
constexpr auto close_location = WM_APP + 2;

void write_result(std::string const& result) {
    DWORD written{};
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), result.data(), static_cast<DWORD>(result.size()), &written, nullptr);
}

winrt::fire_and_forget locate(HWND window, bool prompt) {
    try {
        if (prompt && co_await Geolocator::RequestAccessAsync() != GeolocationAccessStatus::Allowed) {
            write_result(R"({"status":"permission"})");
        } else {
            Geolocator locator;
            auto coordinate = (co_await locator.GetGeopositionAsync(0s, 12s)).Coordinate();
            auto point = coordinate.Point().Position();
            auto ticks = coordinate.Timestamp().time_since_epoch().count();
            auto milliseconds = ticks / 10000 - 11644473600000LL;
            std::ostringstream result;
            result.imbue(std::locale::classic());
            result << std::setprecision(15) << R"({"status":"ok","latitude":)" << point.Latitude
                   << R"(,"longitude":)" << point.Longitude
                   << R"(,"accuracy_m":)" << coordinate.Accuracy()
                   << R"(,"timestamp":)" << milliseconds << '}';
            write_result(result.str());
        }
    } catch (winrt::hresult_access_denied const&) {
        write_result(R"({"status":"permission"})");
    } catch (winrt::hresult_error const&) {
        write_result(R"({"status":"unavailable"})");
    }
    PostMessageW(window, close_location, 0, 0);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
        case fetch_location:
            locate(window, wparam != 0);
            return 0;
        case close_location:
            DestroyWindow(window);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR arguments, int) {
    winrt::init_apartment(winrt::apartment_type::single_threaded);
    bool prompt = std::wstring_view(arguments).find(L"--prompt") != std::wstring_view::npos;
    WNDCLASSW window_class{};
    window_class.lpfnWndProc = window_proc;
    window_class.hInstance = instance;
    window_class.lpszClassName = L"ReMeStudioLocation";
    window_class.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    if (!RegisterClassW(&window_class)) return 1;
    HWND window = CreateWindowExW(WS_EX_TOOLWINDOW, window_class.lpszClassName, L"ReMe Studio Location",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU, CW_USEDEFAULT, CW_USEDEFAULT, 360, 96,
        nullptr, nullptr, instance, nullptr);
    if (!window) return 1;
    if (prompt) {
        CreateWindowW(L"STATIC", L"Waiting for Windows Location Services…", WS_VISIBLE | WS_CHILD,
            12, 14, 320, 25, window, nullptr, instance, nullptr);
        ShowWindow(window, SW_SHOWNORMAL);
        SetForegroundWindow(window);
    }
    PostMessageW(window, fetch_location, prompt, 0);
    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    return 0;
}
