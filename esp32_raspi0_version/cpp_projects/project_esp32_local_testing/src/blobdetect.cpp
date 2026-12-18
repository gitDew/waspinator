#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <deque>

#include "esp_log.h"
#include "blobdetect.h"
#include "consts.hpp"

static const char *TAG = "blob_detect";

BlobDetect::BlobDetect( const uint8_t* pReferenceImage )
    : m_pReferenceImage( new uint8_t[ nImageSize ], [](uint8_t* p){delete [] p;} )
    , m_pDiffImage( new uint8_t[ nBitBufferSize ], [](uint8_t* p){delete [] p;} )
{
    //dh ensure reference image is valid
    assert(pReferenceImage != nullptr);

    //dh copy the reference image
    memcpy(m_pReferenceImage.get(), pReferenceImage, nImageSize);

    //dh image width must be mod 8 == 0 for this algorithm to work
    static_assert( 0 == ( CROPPED_SIZE % 8 ) );
}

BlobDetect::blob BlobDetect::blob_detect_process( const uint8_t *pGrayImage )
{
    //dh ensure we have something valid
    assert(pGrayImage != nullptr );

    //dh this is a lookup table to get bit information in a byte. The meaning of the value is:
    //dh high nibble == number of bits set in a row
    //dh low nibble  == start bit
    //dh in case the byte is 0 then there is not a row of at least for bits in it
    //dh examples:
    //dh 0xfc = 11111100b -> 6 bits in a row, starting at index 2 -> 0x62
    //dh 0xf1 = 11110001b -> 4 bits in a row, starting at index 4 -> 0x44
    //dh 0x0e = 00001110b -> not 4 bits in a row -> 0x00
    //dh 0x0f = 00001111b -> 4 bits in a row, starting at index 0 -> 0x40
    static const uint8_t uByteLookupTable[ 256 ] =
        { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x50,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x42, 0x42, 0x51, 0x60,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x50,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x43, 0x43, 0x43, 0x43, 0x52, 0x52, 0x61, 0x70,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x50,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x42, 0x42, 0x51, 0x60,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x50,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
         0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x53, 0x53, 0x53, 0x53, 0x62, 0x62, 0x71, 0x80 };

    /* dh: now, the basic idea of the algorithm is:
     * Walk the bytes in the bit array and for each byte, look at the lookup table above.
     * If the value from the lookup table is not 0 we have found a start point that might be a blob.
     * In that case create an empty blob struct with min X/Y == pixel position and max X/Y = pixel position.
     * Do then a recursive flood "fill" that is counting and resetting all seen pixels and updates the blob struct accordingly
     * When done, check if the blob is "big enough"
     * At the end, only hold the biggest blob
     *
     * Notice that this algorithm has a weakness. If, for example, a blob would be four pixels width, with 3 pixels in one byte and the following one pixel in the next byte,
     * then we will not detect this in the first moment. But as we are processing real world images of hornets, the chance to get a hit in the next image row (when the object becomes bigger)
     * is high and then we will detect these pixels by the flood fill algorithm
     */

    //dh generate the difference image of reference and current gray image
    _generateDifferenceImage( pGrayImage );

    //dh number of bytes per line
    static const unsigned int uBytesPerLine = ( CROPPED_SIZE >> 3 ) + 2;

    //dh the current address
    const uint8_t* pAddress = m_pDiffImage.get() + uBytesPerLine;

    //dh a final blob result
    BlobDetect::blob cResult;

    //dh walk the bytes
    //dh iterate over y (start at index 1 and walk till CROPPED_SIZE as we have a top and bottom spare line)
    for ( unsigned int y = 1; y <= static_cast< unsigned int >( CROPPED_SIZE ); ++y )
    {
        //dh move on one byte for the spare left byte
        ++pAddress;

        //dh iterate over x (start at index 1 and walk till uBytesPerLine as we have a left and right spare byte)
        for ( unsigned int x = 1; x <= uBytesPerLine; ++x )
        {
            //dh get lookup value
            uint8_t uLookupValue = uByteLookupTable[ *pAddress ];

            //dh check byte value
            if ( 0 != uLookupValue )
            {
                //dh got a hit

                //dh get details
                uint8_t uBitPosition = uLookupValue & 0x0f;

                //dh get pixel X
                unsigned int uPixelX = ( x << 3 ) + uBitPosition;

                //dh a new blob struct
                BlobDetect::blob cBlob( uPixelX, y );

                //dh flood around this pixel
                _floodDetect( uPixelX, y, cBlob );

                //dh check size
                if ( cBlob.uCount > cResult.uCount )
                {
                    //dh take it
                    cResult = cBlob;
                }
            }

            //dh increment
            ++pAddress;
        }

        //dh decrement for the spare byte on the right
        --pAddress;
    }

    //dh only if blob found
    if ( cResult.uCount >= uBlobSizeThreshold )
    {
        //dh  log this
        ESP_LOGD(TAG, "Blob detected: center=(%d,%d), size=%d, bbox=(%d,%d -> %d,%d)",
                 cResult.getCenterX(), cResult.getCenterY(), cResult.uCount,
                 cResult.uMinX, cResult.uMinY,
                 cResult.uMaxX, cResult.uMaxY);

        //dh leave with it
        return cResult;
    }
    else
    {
        //dh log this
        ESP_LOGD(TAG, "No blob found" );

        //dh result with empty one
        return blob();
    }
}

void BlobDetect::_generateDifferenceImage( const uint8_t *pGrayImage )
{
    //dh clean out the diff image
    memset( m_pDiffImage.get(), 0, nBitBufferSize );

    //dh an address counter
    const uint8_t* pAddress1 = pGrayImage;
    const uint8_t* pAddress2 = m_pReferenceImage.get();

    //dh iterate over the rows
    for (int y = 0; y < CROPPED_SIZE; ++y )
    {
        //dh iterate over the columns
        for ( int x = 0; x < CROPPED_SIZE; ++x )
        {
            //dh check if pixel difference exceeds threshold
            if ( std::abs( static_cast<int>(*pAddress1++) - static_cast<int>(*pAddress2++) ) > BlobDetect::uDifferenceThreshold )
            {
                //dh yes, enable this pixel in the binary image
                _setDifferenceImagePixelWithFrameAdjust( x, y );
            }
        }
    }
}

void BlobDetect::_floodDetect( unsigned int uStartX, unsigned int uStartY, /* inout */ BlobDetect::blob& cBlob )
{
    //dh a queue to work on pixel coordinates
    std::deque< std::pair< unsigned int, unsigned int > > quePixels;

    //dh add current value to queue
    quePixels.push_back( std::make_pair( uStartX, uStartY ) );

    //dh iterate over
    while ( false == quePixels.empty() )
    {
        //dh get element
        auto prPixel = quePixels.front();

        //dh and remove it
        quePixels.pop_front();

        //dh work on this element
        unsigned int x = prPixel.first;
        unsigned int y = prPixel.second;

        //dh an or mask
        static const uint8_t uCheckAndMask[] = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 };

        //dh row width
        static const unsigned int uRowWidth = ( ( CROPPED_SIZE >> 3 ) + 2 );

        //dh a mask
        static const uint8_t uSetAndMask[] = { 0xfe, 0xfd, 0xfb, 0xf7, 0xef, 0xdf, 0xbf, 0x7f};

        //dh only if it is still white
        //if ( true == _isDifferenceImagePixelWhite( x, y ) )
        if ( 0 != ( m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * y ] & uCheckAndMask[ x % 8 ] ) )
        {
            //dh check sizes
            if ( x > cBlob.uMaxX ) { cBlob.uMaxX = x; }
            if ( x < cBlob.uMinX ) { cBlob.uMinX = x; }
            if ( y > cBlob.uMaxY ) { cBlob.uMaxY = y; }
            if ( y < cBlob.uMinY ) { cBlob.uMinY = y; }

            //dh increment blob size
            ++cBlob.uCount;

            //dh reset the current pixel
            //_unsetDifferenceImagePixel( x, y );
            m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * y ] &= uSetAndMask[ x % 8 ];

            //dh check top
            //if ( true == _isDifferenceImagePixelWhite( x, y - 1 ) )
            if ( 0 != ( m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * (y-1) ] & uCheckAndMask[ x % 8 ] ) )
            {
                //dh add this
                quePixels.push_back( std::make_pair( x, y - 1 ) );
            }

            //dh check bottom
            //if ( true == _isDifferenceImagePixelWhite( x, y + 1 ) )
            if ( 0 != ( m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * (y+1) ] & uCheckAndMask[ x % 8 ] ) )
            {
                //dh add this
                quePixels.push_back( std::make_pair( x, y + 1 ) );
            }

            //dh check left
            //if ( true == _isDifferenceImagePixelWhite( x - 1, y ) )
            if ( 0 != ( m_pDiffImage.get()[ ( (x-1) >> 3 ) + uRowWidth * y ] & uCheckAndMask[ (x-1) % 8 ] ) )
            {
                //dh add this
                quePixels.push_back( std::make_pair( x - 1 , y ) );
            }

            //dh check right
            //if ( true == _isDifferenceImagePixelWhite( x + 1, y ) )
            if ( 0 != ( m_pDiffImage.get()[ ( (x+1) >> 3 ) + uRowWidth * y ] & uCheckAndMask[ (x+1) % 8 ] ) )
            {
                //dh add this
                quePixels.push_back( std::make_pair( x + 1 , y ) );
            }
        }
    }
}
