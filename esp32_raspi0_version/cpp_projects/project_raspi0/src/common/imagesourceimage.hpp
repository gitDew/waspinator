#ifndef _imagesourceimage_hpp_
#define _imagesourceimage_hpp_

#include <vector>
#include "imagesource.hpp"

//! an image source base class
class ImageSourceImage : public ImageSource
{
    //dh ctor, dtor
private:
    //! ctor
    ImageSourceImage( const std::string& strBasePath, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY );

//dh attributes
private:
    //! desired capture sizes
    unsigned int m_uCaptureSizeX;
    unsigned int m_uCaptureSizeY;

    //! a vector of file names
    std::vector< std::string > m_vecFiles;

    //! a current iterator
    std::vector< std::string >::const_iterator m_cIterator;

//dh methods
public:
    //! a capture method
    virtual void capture( /* out */ cv::Mat& cImage) override;

//dh friends
    friend class ImageSource;
};

#endif // _imagesourceimage_hpp_
