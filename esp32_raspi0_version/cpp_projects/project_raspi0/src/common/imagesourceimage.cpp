#include <filesystem>
#include "imagesourceimage.hpp"

ImageSourceImage::ImageSourceImage(const std::string& strBasePath, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY )
    : m_uCaptureSizeX( uCaptureSizeX )
    , m_uCaptureSizeY( uCaptureSizeY )
{
    //dh iterate over all images
    for ( const auto& cEntry : std::filesystem::directory_iterator( strBasePath ) )
    {
        //dh add entry to vector
        m_vecFiles.push_back( cEntry.path().string() );
    }

    //dh set iterator
    m_cIterator = m_vecFiles.cbegin();
}

void ImageSourceImage::capture(cv::Mat& cImage)
{
    //dh at the end?
    if ( m_vecFiles.cend() == m_cIterator )
    {
        //dh error situation
        throw std::runtime_error( "No more files to read" );
    }

    //dh read image from disk
    cImage = cv::imread(*m_cIterator);

    //dh move on
    ++m_cIterator;

    //dh check for success
    if ( ( true == cImage.empty() ) || ( static_cast< unsigned int >( cImage.cols ) != m_uCaptureSizeX ) || ( static_cast< unsigned int >( cImage.rows ) != m_uCaptureSizeY ) )
    {
        //dh error situation
        throw std::runtime_error( "Invalid image captured" );
    }
}
