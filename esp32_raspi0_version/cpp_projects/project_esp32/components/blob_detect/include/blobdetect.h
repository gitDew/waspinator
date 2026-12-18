#ifndef _blobdetect_hpp_
#define _blobdetect_hpp_

#include <cstdint>
#include <memory>

//dh a blob detection class
class BlobDetect
{
//dh public subclasses
public:
    //dh a blob struct
    struct blob
    {
        //dh ctor, dtor
    public:
        //! default ctor
        blob()
            : uMinX( 0 )
            , uMaxX( 0 )
            , uMinY( 0 )
            , uMaxY( 0 )
            , uCount( 0 )
        {
        }

        //! default ctor
        blob( unsigned int uX, unsigned int uY )
            : uMinX( uX )
            , uMaxX( uX )
            , uMinY( uY )
            , uMaxY( uY )
            , uCount( 0 )
        {
        }

        //dh attributes
    public:
        unsigned int uMinX;
        unsigned int uMaxX;
        unsigned int uMinY;
        unsigned int uMaxY;
        unsigned int uCount;

        //dh methods
    public:
        //! get corrected blob (coordinates reduced by spare lines and columns)
        blob corrected() const
        {
            //dh create temp copy
            blob cTemp( *this );

            //dh update values
            cTemp.uMinX -= 8;
            cTemp.uMaxX -= 8;
            cTemp.uMinY -= 1;
            cTemp.uMaxY -= 1;

            //dh leave with corrected
            return cTemp;
        }

		//! method to get X center
		inline unsigned int getCenterX() const { return ( uMinX + ( ( uMaxX - uMinX ) / 2 ) ); }

		//! method to get Y center
		inline unsigned int getCenterY() const { return ( uMinY + ( ( uMaxY - uMinY ) / 2 ) ); }

		//! method to get width
		inline unsigned int getWidth() const { return ( uMaxX - uMinX ); }
	
		//! method to get heigt
		inline unsigned int getHeight() const { return ( uMaxY - uMinY ); }
    };


//dh ctor, dtor
public:
	//! default ctor
	BlobDetect();
	
	//! dtor
	~BlobDetect();

//dh attributes
public:
    //! the threshold between pixel hue values for binary diff
    static const uint8_t uDifferenceThreshold = 30;

    //! the threshold for a blob size to be treated as relevant
    static const unsigned int uBlobSizeThreshold = 1000;

	//dh the cropped image size
	static const size_t nCroppedSize = 600;
	
    //dh the image size
    static const std::size_t nImageSize = nCroppedSize * nCroppedSize;

    //dh the bit buffer size
    //dh for the algorithm we define a frame around the real image so that the outmost pixels are always black and we never must check for overrunning the frames in white-detection
    //dh for this we need one pixel line on top and bottom plus one spare byte on the left and right frame
    static const std::size_t nBitBufferSize = ( nCroppedSize + 2 ) * ( ( nCroppedSize / 8 ) + 2 );

private:
    //! memory buffer for the reference image
    uint8_t* m_pReferenceImage;

    //! memory buffer for the binary difference image
    std::shared_ptr<uint8_t> m_pDiffImage;

//dh methods
public:
	//! method to do the blob detection
    blob blob_detect_process( const uint8_t *pGrayImage );
	
	//! get raw ptr to the reference image
	inline uint8_t* getMemPtr() { return m_pReferenceImage; }

private:
    //! method to generate the diff image
    void _generateDifferenceImage( const uint8_t *pGrayImage );

    //! method that does white pixel detection in the same recursive way as floodfill works
    void _floodDetect( unsigned int x, unsigned int y, /* inout */ BlobDetect::blob& cBlob );

    //! helper method that unsets a specific pixel in the bit array
    inline void _unsetDifferenceImagePixel( int x, int y )
    {
        //dh a mask
        static const uint8_t uAndMask[] = { 0xfe, 0xfd, 0xfb, 0xf7, 0xef, 0xdf, 0xbf, 0x7f};

        //dh row width
        static const unsigned int uRowWidth = ( ( nCroppedSize >> 3 ) + 2 );

        //dh set it
        m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * y ] &= uAndMask[ x % 8 ];
    }

    //! helper method that checks a specific pixel in the bit array for black or white
    inline bool _isDifferenceImagePixelWhite( int x, int y )
    {
        //dh an or mask
        static const uint8_t uAndMask[] = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 };

        //dh row width
        static const unsigned int uRowWidth = ( ( nCroppedSize >> 3 ) + 2 );

        //dh get it
        return ( 0 != ( m_pDiffImage.get()[ ( x >> 3 ) + uRowWidth * y ] & uAndMask[ x % 8 ] ) );
    }

    //! helper method that sets a specific pixel in the bit array but in this function the x/y coordinates are without our black frame!
    inline void _setDifferenceImagePixelWithFrameAdjust( int x, int y )
    {
        //dh an or mask
        static const uint8_t uOrMask[] = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 };

        //dh set it
        m_pDiffImage.get()[ ( x / 8 ) + /* add the spare column */ 1 + ( ( nCroppedSize / 8 ) + 2 ) * ( y + /* add the spare row */ 1 ) ] |= uOrMask[ x % 8 ];
    }

};

#endif // _blobdetect_hpp_
