#ifndef _imagesourcecamera_hpp_
#define _imagesourcecamera_hpp_

#include <optional>
#include "imagesource.hpp"

//! an image source base class
class ImageSourceCamera : public ImageSource
{
//dh ctor, dtor
private:
    //! ctor
    ImageSourceCamera(unsigned int uCameraId, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY, const std::string& strConfigFilePath );

public:
    //! dtor
    virtual ~ImageSourceCamera();

//dh attributes
private:
    //! the camera id
    unsigned int m_uCameraId;

    //! the video cpture device
    cv::VideoCapture m_cVideoCaptureDevice;

    //! desired capture sizes
    unsigned int m_uCaptureSizeX;
    unsigned int m_uCaptureSizeY;

//dh methods
public:
    //! a capture method
    virtual void capture( /* out */ cv::Mat& cImage) override;

private:
    //! helper function to apply camera settings
    void _applyCameraConfiguration( const std::string& strConfigFilePath );

//dh friends
    friend class ImageSource;
};

#endif // _imagesourcecamera_hpp_
