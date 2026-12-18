/*
 * Camera Control Application
 * 
 * An ncurses-based UI for controlling V4L2 camera settings
 * with the ability to capture and save images as PNG.
 * 
 * Controls: Arrow keys to navigate, Left/Right to adjust values,
 *           Space to toggle booleans, Enter for menu selection,
 *           's' to save image, ESC to exit.
 */

#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <fstream>

#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/videodev2.h>
#include <ncurses.h>

#include "lodepng.h"
#include "version.hpp"

// ============================================================================
// Data Structures
// ============================================================================

struct MenuItem {
    int32_t index;
    std::string name;
};

struct Control {
    uint32_t id;
    std::string name;
    uint32_t type;  // V4L2_CTRL_TYPE_*
    int32_t minimum;
    int32_t maximum;
    int32_t step;
    int32_t default_value;
    int32_t current_value;      // Displayed/pending value (updated by UI)
    int32_t hardware_value;     // Last value actually applied to hardware
    uint32_t flags;
    std::vector<MenuItem> menu_items;  // For menu controls
    std::string ctrl_class;  // "User" or "Camera"
    bool pending;               // True if current_value differs from hardware_value
};

struct Buffer {
    void* start;
    size_t length;
};

// ============================================================================
// Global Variables
// ============================================================================

static int g_fd = -1;
static std::vector<Control> g_controls;
static std::vector<Control> g_preserved_controls;  // Preserved settings from startup
static std::vector<Buffer> g_buffers;
static int g_selected_control = 0;
static int g_scroll_offset = 0;
static std::string g_last_saved_file;
static std::string g_status_message;
static int g_image_counter = 1;
static uint32_t g_width = 0;
static uint32_t g_height = 0;
static uint32_t g_pixel_format = 0;
static bool g_streaming = false;

// ============================================================================
// Forward Declarations
// ============================================================================

static void stop_streaming();
static bool start_streaming();

// ============================================================================
// V4L2 Helper Functions
// ============================================================================

static int xioctl(int fd, unsigned long request, void* arg) {
    int r;
    do {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

static bool open_device(const char* device) {
    g_fd = open(device, O_RDWR | O_NONBLOCK);
    if (g_fd < 0) {
        return false;
    }
    
    struct v4l2_capability cap;
    if (xioctl(g_fd, VIDIOC_QUERYCAP, &cap) < 0) {
        close(g_fd);
        g_fd = -1;
        return false;
    }
    
    if (!(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE)) {
        close(g_fd);
        g_fd = -1;
        return false;
    }
    
    return true;
}

static void close_device() {
    if (g_fd >= 0) {
        close(g_fd);
        g_fd = -1;
    }
}

static std::string get_control_class_name(uint32_t id) {
    uint32_t ctrl_class = V4L2_CTRL_ID2CLASS(id);
    switch (ctrl_class) {
        case V4L2_CTRL_CLASS_USER:
            return "User";
        case V4L2_CTRL_CLASS_CAMERA:
            return "Camera";
        default:
            return "Unknown";
    }
}

static bool is_user_or_camera_control(uint32_t id) {
    uint32_t ctrl_class = V4L2_CTRL_ID2CLASS(id);
    return (ctrl_class == V4L2_CTRL_CLASS_USER || 
            ctrl_class == V4L2_CTRL_CLASS_CAMERA);
}

static void enumerate_menu_items(Control& ctrl) {
    struct v4l2_querymenu querymenu;
    memset(&querymenu, 0, sizeof(querymenu));
    querymenu.id = ctrl.id;
    
    for (querymenu.index = ctrl.minimum; 
         querymenu.index <= (uint32_t)ctrl.maximum; 
         querymenu.index++) {
        if (xioctl(g_fd, VIDIOC_QUERYMENU, &querymenu) == 0) {
            MenuItem item;
            item.index = querymenu.index;
            if (ctrl.type == V4L2_CTRL_TYPE_MENU) {
                item.name = reinterpret_cast<const char*>(querymenu.name);
            } else {
                // Integer menu - show the value
                item.name = std::to_string(querymenu.value);
            }
            ctrl.menu_items.push_back(item);
        }
    }
}

static void enumerate_controls() {
    g_controls.clear();
    
    // Enumerate using extended controls (V4L2_CTRL_FLAG_NEXT_CTRL)
    struct v4l2_queryctrl queryctrl;
    memset(&queryctrl, 0, sizeof(queryctrl));
    queryctrl.id = V4L2_CTRL_FLAG_NEXT_CTRL;
    
    while (xioctl(g_fd, VIDIOC_QUERYCTRL, &queryctrl) == 0) {
        // Only include User Controls and Camera Controls
        if (is_user_or_camera_control(queryctrl.id) &&
            !(queryctrl.flags & V4L2_CTRL_FLAG_DISABLED)) {
            
            Control ctrl;
            ctrl.id = queryctrl.id;
            ctrl.name = reinterpret_cast<const char*>(queryctrl.name);
            ctrl.type = queryctrl.type;
            ctrl.minimum = queryctrl.minimum;
            ctrl.maximum = queryctrl.maximum;
            ctrl.step = queryctrl.step;
            ctrl.default_value = queryctrl.default_value;
            ctrl.flags = queryctrl.flags;
            ctrl.ctrl_class = get_control_class_name(queryctrl.id);
            
            // Get current value
            struct v4l2_control control;
            memset(&control, 0, sizeof(control));
            control.id = ctrl.id;
            if (xioctl(g_fd, VIDIOC_G_CTRL, &control) == 0) {
                ctrl.current_value = control.value;
                ctrl.hardware_value = control.value;
            } else {
                ctrl.current_value = ctrl.default_value;
                ctrl.hardware_value = ctrl.default_value;
            }
            ctrl.pending = false;
            
            // Enumerate menu items if it's a menu type
            if (ctrl.type == V4L2_CTRL_TYPE_MENU || 
                ctrl.type == V4L2_CTRL_TYPE_INTEGER_MENU) {
                enumerate_menu_items(ctrl);
            }
            
            g_controls.push_back(ctrl);
        }
        
        queryctrl.id |= V4L2_CTRL_FLAG_NEXT_CTRL;
    }
    
    // Sort controls: User Controls first, then Camera Controls
    std::stable_sort(g_controls.begin(), g_controls.end(),
        [](const Control& a, const Control& b) {
            if (a.ctrl_class != b.ctrl_class) {
                return a.ctrl_class == "User";
            }
            return false;
        });
}

static bool set_control_value(Control& ctrl, int32_t value) {
    if (ctrl.flags & V4L2_CTRL_FLAG_READ_ONLY) {
        g_status_message = "Error: " + ctrl.name + " is read-only";
        return false;
    }
    
    // Clamp value
    value = std::max(ctrl.minimum, std::min(ctrl.maximum, value));
    
    // Many controls cannot be changed while streaming is active
    // Stop streaming temporarily if needed
    bool was_streaming = g_streaming;
    if (was_streaming) {
        stop_streaming();
    }
    
    struct v4l2_control control;
    memset(&control, 0, sizeof(control));
    control.id = ctrl.id;
    control.value = value;
    
    bool success = false;
    if (xioctl(g_fd, VIDIOC_S_CTRL, &control) == 0) {
        ctrl.current_value = value;
        success = true;
    } else {
        g_status_message = "Error: Failed to set " + ctrl.name + " (" + strerror(errno) + ")";
    }
    
    // Restart streaming if it was active
    if (was_streaming) {
        start_streaming();
    }
    
    return success;
}

static void refresh_control_value(Control& ctrl) {
    struct v4l2_control control;
    memset(&control, 0, sizeof(control));
    control.id = ctrl.id;
    if (xioctl(g_fd, VIDIOC_G_CTRL, &control) == 0) {
        ctrl.hardware_value = control.value;
        // Only update displayed value if not pending
        if (!ctrl.pending) {
            ctrl.current_value = control.value;
        }
    }
}

// Update the displayed/pending value WITHOUT applying to hardware
// This is the fast path for UI responsiveness
static bool set_pending_value(Control& ctrl, int32_t value) {
    if (ctrl.flags & V4L2_CTRL_FLAG_READ_ONLY) {
        g_status_message = "Error: " + ctrl.name + " is read-only";
        return false;
    }
    
    // Clamp value
    value = std::max(ctrl.minimum, std::min(ctrl.maximum, value));
    
    ctrl.current_value = value;
    ctrl.pending = (value != ctrl.hardware_value);
    
    return true;
}

// Count how many controls have pending changes
static int count_pending_changes() {
    int count = 0;
    for (const auto& ctrl : g_controls) {
        if (ctrl.pending) {
            count++;
        }
    }
    return count;
}

// Apply all pending changes to hardware in one batch
// This is called right before capturing an image
static void apply_pending_changes() {
    int applied = 0;
    int failed = 0;
    
    // Stop streaming once before applying all changes
    bool was_streaming = g_streaming;
    if (was_streaming) {
        stop_streaming();
    }
    
    for (auto& ctrl : g_controls) {
        if (ctrl.pending) {
            struct v4l2_control control;
            memset(&control, 0, sizeof(control));
            control.id = ctrl.id;
            control.value = ctrl.current_value;
            
            if (xioctl(g_fd, VIDIOC_S_CTRL, &control) == 0) {
                ctrl.hardware_value = ctrl.current_value;
                ctrl.pending = false;
                applied++;
            } else {
                // Log failure but continue with other controls
                failed++;
            }
        }
    }
    
    // Restart streaming once after all changes
    if (was_streaming) {
        start_streaming();
    }
    
    if (applied > 0 || failed > 0) {
        std::ostringstream msg;
        msg << "Applied " << applied << " change(s)";
        if (failed > 0) {
            msg << ", " << failed << " failed";
        }
        g_status_message = msg.str();
    }
}

static void preserve_settings() {
    // Store a copy of all current control settings
    g_preserved_controls = g_controls;
}

static void restore_preserved_settings() {
    // Restore all controls to their preserved values (applied immediately to hardware)
    // Also clears any pending changes
    for (const auto& preserved : g_preserved_controls) {
        // Find matching control by id
        for (auto& ctrl : g_controls) {
            if (ctrl.id == preserved.id) {
                // Skip read-only, inactive, or grabbed controls
                if (!(ctrl.flags & V4L2_CTRL_FLAG_READ_ONLY) &&
                    !(ctrl.flags & V4L2_CTRL_FLAG_INACTIVE) &&
                    !(ctrl.flags & V4L2_CTRL_FLAG_GRABBED) &&
                    ctrl.type != V4L2_CTRL_TYPE_BUTTON) {
                    if (set_control_value(ctrl, preserved.current_value)) {
                        // Update hardware_value and clear pending flag
                        ctrl.hardware_value = ctrl.current_value;
                        ctrl.pending = false;
                    }
                } else {
                    // For read-only controls, just clear pending state
                    ctrl.pending = false;
                }
                break;
            }
        }
    }
}

// ============================================================================
// Video Capture Functions
// ============================================================================

static bool init_capture() {
    // Get current format
    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    
    if (xioctl(g_fd, VIDIOC_G_FMT, &fmt) < 0) {
        return false;
    }
    
    g_width = fmt.fmt.pix.width;
    g_height = fmt.fmt.pix.height;
    g_pixel_format = fmt.fmt.pix.pixelformat;
    
    // Try to set a common format (prefer YUYV, then MJPEG, then RGB)
    // First try YUYV
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    if (xioctl(g_fd, VIDIOC_S_FMT, &fmt) == 0) {
        g_pixel_format = fmt.fmt.pix.pixelformat;
        g_width = fmt.fmt.pix.width;
        g_height = fmt.fmt.pix.height;
    } else {
        // Try RGB24
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_RGB24;
        if (xioctl(g_fd, VIDIOC_S_FMT, &fmt) == 0) {
            g_pixel_format = fmt.fmt.pix.pixelformat;
            g_width = fmt.fmt.pix.width;
            g_height = fmt.fmt.pix.height;
        }
        // else keep the original format
    }
    
    // Request buffers
    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    
    if (xioctl(g_fd, VIDIOC_REQBUFS, &req) < 0) {
        return false;
    }
    
    if (req.count < 2) {
        return false;
    }
    
    // Map buffers
    g_buffers.resize(req.count);
    for (unsigned int i = 0; i < req.count; i++) {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        
        if (xioctl(g_fd, VIDIOC_QUERYBUF, &buf) < 0) {
            return false;
        }
        
        g_buffers[i].length = buf.length;
        g_buffers[i].start = mmap(NULL, buf.length, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, g_fd, buf.m.offset);
        
        if (g_buffers[i].start == MAP_FAILED) {
            return false;
        }
    }
    
    return true;
}

static void cleanup_capture() {
    for (auto& buf : g_buffers) {
        if (buf.start != MAP_FAILED && buf.start != nullptr) {
            munmap(buf.start, buf.length);
        }
    }
    g_buffers.clear();
}

static bool start_streaming() {
    // Queue buffers
    for (unsigned int i = 0; i < g_buffers.size(); i++) {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        
        if (xioctl(g_fd, VIDIOC_QBUF, &buf) < 0) {
            return false;
        }
    }
    
    // Start streaming
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(g_fd, VIDIOC_STREAMON, &type) < 0) {
        return false;
    }
    
    g_streaming = true;
    return true;
}

static void stop_streaming() {
    if (g_streaming) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(g_fd, VIDIOC_STREAMOFF, &type);
        g_streaming = false;
    }
}

// ============================================================================
// Image Conversion Functions
// ============================================================================

static void yuyv_to_rgb(const uint8_t* yuyv, uint8_t* rgb, 
                        uint32_t width, uint32_t height) {
    for (uint32_t i = 0; i < width * height / 2; i++) {
        int y0 = yuyv[4*i + 0];
        int u  = yuyv[4*i + 1];
        int y1 = yuyv[4*i + 2];
        int v  = yuyv[4*i + 3];
        
        u -= 128;
        v -= 128;
        
        int r, g, b;
        
        // First pixel
        r = y0 + (1.370705 * v);
        g = y0 - (0.337633 * u) - (0.698001 * v);
        b = y0 + (1.732446 * u);
        
        rgb[6*i + 0] = std::max(0, std::min(255, r));
        rgb[6*i + 1] = std::max(0, std::min(255, g));
        rgb[6*i + 2] = std::max(0, std::min(255, b));
        
        // Second pixel
        r = y1 + (1.370705 * v);
        g = y1 - (0.337633 * u) - (0.698001 * v);
        b = y1 + (1.732446 * u);
        
        rgb[6*i + 3] = std::max(0, std::min(255, r));
        rgb[6*i + 4] = std::max(0, std::min(255, g));
        rgb[6*i + 5] = std::max(0, std::min(255, b));
    }
}

// ============================================================================
// INI File Functions
// ============================================================================

static const char* INI_FILENAME = "hornetcam.ini";

static bool save_settings_to_ini() {
    std::ofstream file(INI_FILENAME);
    if (!file.is_open()) {
        g_status_message = "Error: Cannot create " + std::string(INI_FILENAME);
        return false;
    }
    
    file << "# Camera settings saved by camctrl" << std::endl;
    file << "# Format: control_id=value" << std::endl;
    file << std::endl;
    
    file << "[CameraSettings]" << std::endl;
    
    int saved_count = 0;
    for (const auto& ctrl : g_controls) {
        // Skip read-only, inactive, grabbed controls, and buttons
        if ((ctrl.flags & V4L2_CTRL_FLAG_READ_ONLY) ||
            (ctrl.flags & V4L2_CTRL_FLAG_INACTIVE) ||
            (ctrl.flags & V4L2_CTRL_FLAG_GRABBED) ||
            ctrl.type == V4L2_CTRL_TYPE_BUTTON) {
            continue;
        }
        
        // Write control: use the current value (what's displayed/pending)
        // Format: control_id=value ; control_name
        file << ctrl.id << "=" << ctrl.current_value << " ; " << ctrl.name << std::endl;
        saved_count++;
    }
    
    file.close();
    
    g_status_message = "Saved " + std::to_string(saved_count) + " settings to " + INI_FILENAME;
    return true;
}

// ============================================================================
// Image Capture and Save Functions
// ============================================================================

static bool capture_and_save_image() {
    if (!g_streaming) {
        if (!start_streaming()) {
            g_status_message = "Error: Failed to start streaming";
            return false;
        }
    }
    
    // Wait for a frame
    fd_set fds;
    struct timeval tv;
    int r;
    
    FD_ZERO(&fds);
    FD_SET(g_fd, &fds);
    
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    
    r = select(g_fd + 1, &fds, NULL, NULL, &tv);
    
    if (r == -1) {
        g_status_message = "Error: select() failed";
        return false;
    }
    
    if (r == 0) {
        g_status_message = "Error: Timeout waiting for frame";
        return false;
    }
    
    // Dequeue buffer
    struct v4l2_buffer buf;
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    
    if (xioctl(g_fd, VIDIOC_DQBUF, &buf) < 0) {
        g_status_message = "Error: Failed to dequeue buffer";
        return false;
    }
    
    // Convert to RGB
    std::vector<uint8_t> rgb_data(g_width * g_height * 3);
    
    if (g_pixel_format == V4L2_PIX_FMT_YUYV) {
        yuyv_to_rgb(static_cast<uint8_t*>(g_buffers[buf.index].start),
                    rgb_data.data(), g_width, g_height);
    } else if (g_pixel_format == V4L2_PIX_FMT_RGB24) {
        memcpy(rgb_data.data(), g_buffers[buf.index].start, 
               g_width * g_height * 3);
    } else {
        // Try to handle as YUYV anyway (common format)
        yuyv_to_rgb(static_cast<uint8_t*>(g_buffers[buf.index].start),
                    rgb_data.data(), g_width, g_height);
    }
    
    // Requeue buffer
    if (xioctl(g_fd, VIDIOC_QBUF, &buf) < 0) {
        g_status_message = "Warning: Failed to requeue buffer";
    }
    
    // Generate filename
    std::ostringstream filename;
    filename << "capture_" << std::setfill('0') << std::setw(4) 
             << g_image_counter << ".png";
    
    // Save as PNG using lodepng
    unsigned error = lodepng::encode(filename.str(), rgb_data, g_width, g_height, LCT_RGB);
    
    if (error) {
        g_status_message = "Error: " + std::string(lodepng_error_text(error));
        return false;
    }
    
    g_last_saved_file = filename.str();
    g_status_message = "Saved: " + g_last_saved_file;
    g_image_counter++;
    
    return true;
}

// ============================================================================
// NCurses UI Functions
// ============================================================================

static void init_ui() {
    initscr();
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);
    timeout(100);  // Non-blocking input with 100ms timeout
    
    if (has_colors()) {
        start_color();
        init_pair(1, COLOR_WHITE, COLOR_BLUE);   // Header
        init_pair(2, COLOR_BLACK, COLOR_WHITE);  // Selected
        init_pair(3, COLOR_YELLOW, COLOR_BLACK); // Value
        init_pair(4, COLOR_GREEN, COLOR_BLACK);  // Status
        init_pair(5, COLOR_RED, COLOR_BLACK);    // Read-only
        init_pair(6, COLOR_CYAN, COLOR_BLACK);   // Section header
    }
}

static void cleanup_ui() {
    endwin();
}

static std::string get_control_type_string(uint32_t type) {
    switch (type) {
        case V4L2_CTRL_TYPE_INTEGER: return "INT";
        case V4L2_CTRL_TYPE_BOOLEAN: return "BOOL";
        case V4L2_CTRL_TYPE_MENU: return "MENU";
        case V4L2_CTRL_TYPE_INTEGER_MENU: return "IMENU";
        case V4L2_CTRL_TYPE_BUTTON: return "BTN";
        case V4L2_CTRL_TYPE_INTEGER64: return "INT64";
        case V4L2_CTRL_TYPE_BITMASK: return "BITS";
        default: return "???";
    }
}

static std::string get_value_display(const Control& ctrl) {
    std::ostringstream oss;
    
    switch (ctrl.type) {
        case V4L2_CTRL_TYPE_BOOLEAN:
            return ctrl.current_value ? "[X]" : "[ ]";
            
        case V4L2_CTRL_TYPE_MENU:
        case V4L2_CTRL_TYPE_INTEGER_MENU:
            for (const auto& item : ctrl.menu_items) {
                if (item.index == ctrl.current_value) {
                    return item.name;
                }
            }
            return std::to_string(ctrl.current_value);
            
        case V4L2_CTRL_TYPE_BUTTON:
            return "[Press Enter]";
            
        case V4L2_CTRL_TYPE_INTEGER:
        default:
            oss << ctrl.current_value;
            if (ctrl.minimum != ctrl.maximum) {
                oss << " [" << ctrl.minimum << ".." << ctrl.maximum << "]";
            }
            return oss.str();
    }
}

static void draw_progress_bar(int y, int x, int width, const Control& ctrl) {
    if (ctrl.type != V4L2_CTRL_TYPE_INTEGER || ctrl.minimum >= ctrl.maximum) {
        return;
    }
    
    float ratio = static_cast<float>(ctrl.current_value - ctrl.minimum) / 
                  static_cast<float>(ctrl.maximum - ctrl.minimum);
    int filled = static_cast<int>(ratio * (width - 2));
    
    mvaddch(y, x, '[');
    for (int i = 0; i < width - 2; i++) {
        if (i < filled) {
            addch('=');
        } else if (i == filled) {
            addch('>');
        } else {
            addch(' ');
        }
    }
    addch(']');
}

static void draw_ui() {
    clear();
    
    int max_y, max_x;
    getmaxyx(stdscr, max_y, max_x);
    
    // Header
    attron(COLOR_PAIR(1) | A_BOLD);
    mvhline(0, 0, ' ', max_x);
    int pending = count_pending_changes();
    if (pending > 0) {
        mvprintw(0, 2, "Camera Control - /dev/video0 (%dx%d) [%d pending]", g_width, g_height, pending);
    } else {
        mvprintw(0, 2, "Camera Control - /dev/video0 (%dx%d)", g_width, g_height);
    }
    attroff(COLOR_PAIR(1) | A_BOLD);
    
    // Help line
    attron(A_DIM);
    mvprintw(1, 2, "UP/DOWN: Navigate | LEFT/RIGHT: Adjust | SPACE: Toggle | s: Save image | S: Save settings | r: Revert | ESC: Exit");
    attroff(A_DIM);
    
    // Calculate visible area
    int list_start_y = 3;
    int list_height = max_y - 5;  // Leave room for header and footer
    
    // Adjust scroll offset
    if (g_selected_control < g_scroll_offset) {
        g_scroll_offset = g_selected_control;
    }
    if (g_selected_control >= g_scroll_offset + list_height) {
        g_scroll_offset = g_selected_control - list_height + 1;
    }
    
    // Draw controls
    std::string current_class;
    int y = list_start_y;
    
    for (int i = g_scroll_offset; i < static_cast<int>(g_controls.size()) && y < max_y - 2; i++) {
        const Control& ctrl = g_controls[i];
        
        // Section header
        if (ctrl.ctrl_class != current_class) {
            current_class = ctrl.ctrl_class;
            attron(COLOR_PAIR(6) | A_BOLD);
            mvprintw(y, 2, "=== %s Controls ===", current_class.c_str());
            attroff(COLOR_PAIR(6) | A_BOLD);
            y++;
            if (y >= max_y - 2) break;
        }
        
        bool is_selected = (i == g_selected_control);
        bool is_readonly = (ctrl.flags & V4L2_CTRL_FLAG_READ_ONLY) ||
                          (ctrl.flags & V4L2_CTRL_FLAG_INACTIVE) ||
                          (ctrl.flags & V4L2_CTRL_FLAG_GRABBED);
        
        // Selection highlight
        if (is_selected) {
            attron(COLOR_PAIR(2));
        }
        
        // Control name
        mvhline(y, 0, ' ', max_x);
        
        if (is_readonly) {
            attron(COLOR_PAIR(5));
        }
        
        std::string type_str = get_control_type_string(ctrl.type);
        mvprintw(y, 2, "[%5s] %-30.30s", type_str.c_str(), ctrl.name.c_str());
        
        if (is_readonly) {
            attroff(COLOR_PAIR(5));
        }
        
        // Value display
        int value_x = 44;
        std::string value_str = get_value_display(ctrl);
        
        if (!is_selected && !is_readonly) {
            attron(COLOR_PAIR(3));
        }
        
        mvprintw(y, value_x, "%s", value_str.c_str());
        
        if (!is_selected && !is_readonly) {
            attroff(COLOR_PAIR(3));
        }
        
        // Progress bar for integer controls
        if (ctrl.type == V4L2_CTRL_TYPE_INTEGER && max_x > 90) {
            int bar_x = max_x - 22;
            int bar_width = 20;
            draw_progress_bar(y, bar_x, bar_width, ctrl);
        }
        
        // Read-only indicator or pending indicator
        if (is_readonly) {
            mvprintw(y, max_x - 4, "(RO)");
        } else if (ctrl.pending) {
            // Show pending indicator in yellow
            attron(COLOR_PAIR(3) | A_BOLD);
            mvprintw(y, max_x - 3, "(*)");
            attroff(COLOR_PAIR(3) | A_BOLD);
        }
        
        if (is_selected) {
            attroff(COLOR_PAIR(2));
        }
        
        y++;
    }
    
    // Scroll indicator
    if (g_controls.size() > static_cast<size_t>(list_height)) {
        int scrollbar_height = list_height;
        int thumb_size = std::max(1, scrollbar_height * list_height / 
                                  static_cast<int>(g_controls.size()));
        int thumb_pos = scrollbar_height * g_scroll_offset / 
                        static_cast<int>(g_controls.size());
        
        for (int i = 0; i < scrollbar_height; i++) {
            mvaddch(list_start_y + i, max_x - 1, 
                   (i >= thumb_pos && i < thumb_pos + thumb_size) ? ACS_BLOCK : ACS_VLINE);
        }
    }
    
    // Status bar
    attron(COLOR_PAIR(4));
    mvhline(max_y - 2, 0, '-', max_x);
    if (!g_status_message.empty()) {
        mvprintw(max_y - 1, 2, "%s", g_status_message.c_str());
    }
    // Version info at bottom right
    std::string version_str = "v" + version::strVersion;
    mvprintw(max_y - 1, max_x - static_cast<int>(version_str.length()) - 1, "%s", version_str.c_str());
    attroff(COLOR_PAIR(4));
    
    refresh();
}

static void handle_input(int ch) {
    if (g_controls.empty()) return;
    
    Control& ctrl = g_controls[g_selected_control];
    
    switch (ch) {
        case KEY_UP:
            if (g_selected_control > 0) {
                g_selected_control--;
            }
            break;
            
        case KEY_DOWN:
            if (g_selected_control < static_cast<int>(g_controls.size()) - 1) {
                g_selected_control++;
            }
            break;
            
        case KEY_LEFT:
            if (ctrl.type == V4L2_CTRL_TYPE_INTEGER) {
                set_pending_value(ctrl, ctrl.current_value - ctrl.step);
            } else if (ctrl.type == V4L2_CTRL_TYPE_MENU || 
                       ctrl.type == V4L2_CTRL_TYPE_INTEGER_MENU) {
                // Find previous valid menu item
                for (auto it = ctrl.menu_items.rbegin(); it != ctrl.menu_items.rend(); ++it) {
                    if (it->index < ctrl.current_value) {
                        set_pending_value(ctrl, it->index);
                        break;
                    }
                }
            } else if (ctrl.type == V4L2_CTRL_TYPE_BOOLEAN) {
                set_pending_value(ctrl, 0);
            }
            break;
            
        case KEY_RIGHT:
            if (ctrl.type == V4L2_CTRL_TYPE_INTEGER) {
                set_pending_value(ctrl, ctrl.current_value + ctrl.step);
            } else if (ctrl.type == V4L2_CTRL_TYPE_MENU || 
                       ctrl.type == V4L2_CTRL_TYPE_INTEGER_MENU) {
                // Find next valid menu item
                for (const auto& item : ctrl.menu_items) {
                    if (item.index > ctrl.current_value) {
                        set_pending_value(ctrl, item.index);
                        break;
                    }
                }
            } else if (ctrl.type == V4L2_CTRL_TYPE_BOOLEAN) {
                set_pending_value(ctrl, 1);
            }
            break;
            
        case ' ':  // Space - toggle boolean
            if (ctrl.type == V4L2_CTRL_TYPE_BOOLEAN) {
                set_pending_value(ctrl, ctrl.current_value ? 0 : 1);
            }
            break;
            
        case '\n':
        case KEY_ENTER:
            if (ctrl.type == V4L2_CTRL_TYPE_BUTTON) {
                // Buttons are applied immediately (they are actions, not settings)
                set_control_value(ctrl, 1);
                g_status_message = "Button pressed: " + ctrl.name;
            } else if (ctrl.type == V4L2_CTRL_TYPE_MENU ||
                       ctrl.type == V4L2_CTRL_TYPE_INTEGER_MENU) {
                // Cycle through menu items
                bool found_next = false;
                for (const auto& item : ctrl.menu_items) {
                    if (item.index > ctrl.current_value) {
                        set_pending_value(ctrl, item.index);
                        found_next = true;
                        break;
                    }
                }
                if (!found_next && !ctrl.menu_items.empty()) {
                    set_pending_value(ctrl, ctrl.menu_items.front().index);
                }
            }
            break;
            
        case 's':
            // Apply all pending changes to hardware before capturing
            apply_pending_changes();
            capture_and_save_image();
            break;
            
        case 'S':
            // Save current settings to INI file
            save_settings_to_ini();
            break;
            
        case 'r':
        case 'R':
            // Revert to preserved settings from startup
            restore_preserved_settings();
            g_status_message = "Settings reverted to startup values";
            break;
            
        case 'd':
        case 'D':
            // Reset to default (pending, will be applied on capture)
            if (ctrl.type != V4L2_CTRL_TYPE_BUTTON) {
                set_pending_value(ctrl, ctrl.default_value);
                g_status_message = "Reset to default (pending): " + ctrl.name;
            }
            break;
            
        case KEY_PPAGE:  // Page Up
            g_selected_control = std::max(0, g_selected_control - 10);
            break;
            
        case KEY_NPAGE:  // Page Down
            g_selected_control = std::min(static_cast<int>(g_controls.size()) - 1, 
                                          g_selected_control + 10);
            break;
            
        case KEY_HOME:
            g_selected_control = 0;
            break;
            
        case KEY_END:
            g_selected_control = static_cast<int>(g_controls.size()) - 1;
            break;
    }
}

// ============================================================================
// Main Function
// ============================================================================

int main(int argc, char* argv[])
{
    const char* device = "/dev/video0";

    if (argc > 1) {
        device = argv[1];
    }

    // Open device
    if (!open_device(device)) {
        std::cerr << "Error: Cannot open " << device << ": " << strerror(errno) << std::endl;
        std::cerr << "Make sure the device exists and you have permission to access it." << std::endl;
        return 1;
    }
    
    // Initialize capture
    if (!init_capture()) {
        std::cerr << "Error: Failed to initialize capture" << std::endl;
        close_device();
        return 1;
    }
    
    // Enumerate controls
    enumerate_controls();
    
    if (g_controls.empty()) {
        std::cerr << "Warning: No User or Camera controls found" << std::endl;
    }
    
    // Preserve current settings on startup
    preserve_settings();
    
    // Initialize UI
    init_ui();
    
    g_status_message = "Ready. Press 's' to capture, ESC to exit.";
    
    // Main loop
    bool running = true;
    bool bChangeNeeded = true;
    while (running)
    {
        if ( true == bChangeNeeded )
        {
            draw_ui();
            bChangeNeeded = false;
        }
        
        int ch = getch();
        
        if (ch == 27) {  // ESC
            running = false;
        } else if (ch != ERR) {
            handle_input(ch);
            bChangeNeeded = true;
        }
        
        // Periodically refresh control values (some may change externally)
        static int refresh_counter = 0;
        if (++refresh_counter >= 50) {  // Every ~5 seconds
            refresh_counter = 0;
            for (auto& ctrl : g_controls) {
                refresh_control_value(ctrl);
                bChangeNeeded = true;
            }
        }
    }
    
    // Restore preserved settings before exiting
    restore_preserved_settings();
    
    // Cleanup
    cleanup_ui();
    stop_streaming();
    cleanup_capture();
    close_device();
    
    std::cout << "Goodbye! Camera settings restored to startup values." << std::endl;
    
    return 0;
}
