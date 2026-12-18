#include "imagesourcecamera.hpp"

#include <fstream>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <cstring>
#include <iostream>

namespace detail
{

int ioctl(int fd, unsigned long request, void* arg)
{
    int r;
    do
    {
        r = ::ioctl(fd, request, arg);
    }
    while (r == -1 && errno == EINTR);

    return r;
}

} // namespace

ImageSourceCamera::ImageSourceCamera(unsigned int uCameraId, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY, const std::string& strConfigFilePath )
    : m_uCameraId( uCameraId )
    , m_cVideoCaptureDevice( uCameraId, cv::CAP_V4L2 )
    , m_uCaptureSizeX( uCaptureSizeX )
    , m_uCaptureSizeY( uCaptureSizeY )
{
    //dh check if we have it
    if ( false == m_cVideoCaptureDevice.isOpened() )
    {
        //dh error situation
        throw std::runtime_error( "Failed to open camera " + std::to_string( uCameraId ) );
    }

    //dh only if we have a config file
    if ( false == strConfigFilePath.empty() )
    {
        //dh apply camera settings
        _applyCameraConfiguration( strConfigFilePath );
    }

    //dh set camera resolution first (before setting format)
    m_cVideoCaptureDevice.set(cv::CAP_PROP_FRAME_WIDTH, m_uCaptureSizeX );
    m_cVideoCaptureDevice.set(cv::CAP_PROP_FRAME_HEIGHT, m_uCaptureSizeY );
    m_cVideoCaptureDevice.set(cv::CAP_PROP_BUFFERSIZE, 1 );
}

ImageSourceCamera::~ImageSourceCamera()
{
    //dh clean up
    m_cVideoCaptureDevice.release();
}

void ImageSourceCamera::capture(cv::Mat& cImage)
{
    //dh take image
    bool bResult = m_cVideoCaptureDevice.read(cImage);

#ifdef CROSSCOMPILE_SYSTEM

    //dh check for success
    if ( ( false == bResult ) || ( true == cImage.empty() ) || ( static_cast< int >( m_uCaptureSizeX ) != cImage.cols ) || ( static_cast< int >( m_uCaptureSizeY ) != cImage.rows ) )
    {
        //dh error situation
        throw std::runtime_error( "Invalid image captured" );
    }

#else // CROSSCOMPILE_SYSTEM

    //dh check for success
    if ( ( false == bResult ) || ( true == cImage.empty() ) )
    {
        //dh error situation
        throw std::runtime_error( "Invalid image captured" );
    }

    //dh check sizes
    if ( ( static_cast< int >( m_uCaptureSizeX ) != cImage.cols ) || ( static_cast< int >( m_uCaptureSizeY ) != cImage.rows ) )
    {
        //dh an output array
        cv::Mat cResizedImage;

        //dh scale image up
        cv::resize( cImage, cResizedImage, cv::Size( m_uCaptureSizeX, m_uCaptureSizeY ) );

        //dh copy back
        cImage = cResizedImage;

        //dh final check
        if ( ( static_cast< int >( m_uCaptureSizeX ) != cImage.cols ) || ( static_cast< int >( m_uCaptureSizeY ) != cImage.rows ) )
        {
            //dh error situation
            throw std::runtime_error( "Invalid image captured" );
        }
    }

#endif // CROSSCOMPILE_SYSTEM
}

void ImageSourceCamera::_applyCameraConfiguration( const std::string& strConfigFilePath )
{
    //dh open ini file
    std::ifstream file(strConfigFilePath);

    if (!file.is_open()) {
        throw std::runtime_error("Cannot open settings file: " + std::string(strConfigFilePath));
    }

    //dh open the camera device directly via V4L2
    std::string devicePath = "/dev/video" + std::to_string(m_uCameraId);
    int fd = open(devicePath.c_str(), O_RDWR);
    if (fd < 0) {
        throw std::runtime_error("Cannot open camera device for settings: " + devicePath);
    }

    std::string line;
    int applied_count = 0;
    int failed_count = 0;

    while (std::getline(file, line)) {
        //dh skip empty lines and comments
        if (line.empty() || line.at(0) == '#' || line.at(0) == '[') {
            continue;
        }

        //dh find the '=' separator
        std::size_t equalPos = line.find('=');
        if (equalPos == std::string::npos) {
            continue;
        }

        //dh extract control id
        std::string idStr = line.substr(0, equalPos);

        //dh extract value (stop at ';' if present for comment)
        std::string valueStr = line.substr(equalPos + 1);
        std::size_t commentPos = valueStr.find(';');
        if (commentPos != std::string::npos) {
            valueStr = valueStr.substr(0, commentPos);
        }

        //dh trim whitespace
        while (!idStr.empty() && (idStr.back() == ' ' || idStr.back() == '\t')) {
            idStr.pop_back();
        }
        while (!valueStr.empty() && (valueStr.front() == ' ' || valueStr.front() == '\t')) {
            valueStr.erase(0, 1);
        }
        while (!valueStr.empty() && (valueStr.back() == ' ' || valueStr.back() == '\t')) {
            valueStr.pop_back();
        }

        try {
            uint32_t controlId = static_cast<uint32_t>(std::stoul(idStr));
            int32_t value = std::stoi(valueStr);

            //dh apply the control
            struct v4l2_control control;
            memset(&control, 0, sizeof(control));
            control.id = controlId;
            control.value = value;

            if ( detail::ioctl(fd, VIDIOC_S_CTRL, &control) == 0)
            {
                applied_count++;
            } else {
                failed_count++;
                std::cerr << "Warning: Failed to set control " << controlId << " to " << value << std::endl;
            }
        } catch (const std::exception& e) {
            //dh skip invalid lines
            continue;
        }
    }

    file.close();
    close(fd);

    std::cout << "Applied " << applied_count << " camera settings from " << strConfigFilePath;
    if (failed_count > 0) {
        std::cout << " (" << failed_count << " failed)";
    }
    std::cout << std::endl;
}
