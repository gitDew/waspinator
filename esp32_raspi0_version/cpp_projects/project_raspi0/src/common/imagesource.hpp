#ifndef _imagesource_hpp_
#define _imagesource_hpp_

#include <memory>
#include <opencv2/opencv.hpp>

//! an image source base class
class ImageSource
{
//dh private subclasses
private:
    //! a source enum
    enum class ESource
    {
        Camera,
        Images
    };

//dh ctor, dtor
public:
    //! virtual dtor
    virtual ~ImageSource() = default;

//dh methods
public:
    //! factory method
    static std::shared_ptr< ImageSource > create(const std::string &strImageSource, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY, const std::string& strConfigFilePath );

    //! a capture method
    virtual void capture( /* out */ cv::Mat& cImage) = 0;

private:
    //! helper function to parse the source
    static std::pair< ESource, std::string > _parse( const std::string& strSourceIdentifier );
};

#endif // _imagesource_hpp_
