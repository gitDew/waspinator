#include <cassert>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include "cameracalibration.hpp"

#define BLUE    0
#define GREEN   1
#define RED     2

CameraCalibration::CameraCalibration( const std::string& strCalibrationFile )
{
    //dh try to open the file
    std::ifstream cCalibrationFile(strCalibrationFile, std::ios::binary);

    //dh check if found
    if ( false == cCalibrationFile.is_open() )
    {
        //dh error situation
        throw std::runtime_error("Failed to load calibration file. file not found: " + strCalibrationFile );
    }

    //dh read white balance gains (3 doubles)
    cCalibrationFile.read( reinterpret_cast<char*>( &m_vecWhiteBalanceGains[0] ), 3 * sizeof(double) );
    
    //dh read black luminance value (1 double)
    cCalibrationFile.read( reinterpret_cast<char*>( &m_dBlackLuminance ), sizeof(double) );

    //dh check for error
    if ( false == cCalibrationFile.good() )
    {
        //dh error situation
        throw std::runtime_error("Failed to load calibration file. Invalid file: " + strCalibrationFile );
    }

    //dh build the lookup tables
    _buildLookupTables();
}

void CameraCalibration::apply( /* inout */ cv::Mat& cImage )
{
    //dh little check
    assert( CV_8UC3 == cImage.type() );

    //dh a vector of images per channel
    std::vector<cv::Mat> vecChannels(3);

    //dh split the image into the color channels
    cv::split(cImage, vecChannels);

    //dh apply the lookup table value to each of the channels
    cv::LUT(vecChannels[BLUE], m_cLutBlue, vecChannels[BLUE]);
    cv::LUT(vecChannels[GREEN], m_cLutGreen, vecChannels[GREEN]);
    cv::LUT(vecChannels[RED], m_cLutRed, vecChannels[RED]);

    //dh merge channels back
    cv::merge(vecChannels, cImage);
}

void CameraCalibration::calibrate( const cv::Mat& cUncalibratedReferenceImage, const std::string& strCalibrationFile)
{
    //dh check image
    if ( ( CV_8UC3 != cUncalibratedReferenceImage.type() ) || ( 800 != cUncalibratedReferenceImage.rows ) || ( 800 != cUncalibratedReferenceImage.cols ) )
    {
        //dh error situation
        throw std::runtime_error( "Uncalibrated reference image is in the wrong format" );
    }

    //dh detect the calibration ring in the image
    CalibrationRing cRing = _detectCalibrationRing(cUncalibratedReferenceImage);
    
    //dh get the ring colors
    cv::Vec3d vecWhiteColor = _sampleRingColor( cUncalibratedReferenceImage, cRing, 0.0f, 0.45f);
    cv::Vec3d vecBlackColor = _sampleRingColor( cUncalibratedReferenceImage, cRing, 0.55f, 0.95f);
    
    //dh calculate luminance to 0.114*B + 0.587*G + 0.299*R. In other words: Figure out "how black" black really is
    double dBlackLuminance = 0.114 * vecBlackColor[BLUE] + 0.587 * vecBlackColor[GREEN] + 0.299 * vecBlackColor[RED];
    
    //dh a vector for gains
    cv::Vec3d vecWhiteBalanceGains;

    //dh iterate over all three colors
    for (int c = 0; c < 3; ++c)
    {
        //dh get range from white to black (based on the white BGR color value)
        double dRange = vecWhiteColor[c] - dBlackLuminance;

        //dh we must have a reasonable difference here, because we subtract black (ideally 0.0) from white (ideally 255.0)
        if (dRange > 1.0)
        {
            //dh calculate the gains value
            vecWhiteBalanceGains[c] = 255.0 / dRange;
        }
        else
        {
            //dh error situation
            throw std::runtime_error("Failed to do calibration (no reasonable b/w difference)");
        }
    }

    {
        //dh a calibration file
        std::ofstream cCalibrationFile( strCalibrationFile, std::ios::binary );

        //dh check for error
        if ( false == cCalibrationFile.is_open() )
        {
            //dh error situation
            throw std::runtime_error( "Failed to open the calibration data file: " + strCalibrationFile );
        }

        //dh write the white balance gains
        cCalibrationFile.write(reinterpret_cast<const char*>(&vecWhiteBalanceGains[0]), 3 * sizeof(double));

        //dh and write the black luminance
        cCalibrationFile.write(reinterpret_cast<const char*>(&dBlackLuminance), sizeof(double));
    }
}

CameraCalibration::CalibrationRing CameraCalibration::_detectCalibrationRing(const cv::Mat& cImageBGR)
{
    //dh a grayscale image
    cv::Mat cImageGray;

    //dh convert the image to grayscale for detection
    cv::cvtColor(cImageBGR, cImageGray, cv::COLOR_BGR2GRAY);

    //dh a binary image
    cv::Mat cImageBinary;

    //dh create the black white image by threshold to detect the outer black ring of the calibration ring
    cv::threshold(cImageGray, cImageBinary, 50, 255, cv::THRESH_BINARY_INV);

    //dh a vector of contours
    std::vector<std::vector<cv::Point>> vecContours;

    //dh find contours of the black regions
    cv::findContours(cImageBinary, vecContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    //dh we must find contours
    if (true == vecContours.empty())
    {
        //dh error situation
        throw std::runtime_error("Failed to do calibration (no calibration ring detected [1])");
    }

    //dh ---- find the largest circular contour ---

    //dh an area size cache
    double dMaxAreaSize = 0;

    //dh index of best found contour. Initialized with magic -1 == no contour
    int iIndexBestContour = -1;

    //dh iterate over all contours
    for ( std::size_t n = 0; n < vecContours.size(); ++n)
    {
        //dh calculate area of this contour
        double dArea = cv::contourArea(vecContours[n]);

        //dh bigger as before ones?
        if (dArea > dMaxAreaSize)
        {
            //dh get perimeter of this contour
            double dPerimeter = cv::arcLength(vecContours[n], true);

            //dh calculate its circularity level (in other words: how round it is)
            double dCircularityLevel = 4.0 * CV_PI * dArea / (dPerimeter * dPerimeter);

            //dh we only take contaours that are reasonybly round
            if (dCircularityLevel > 0.7)
            {
                //dh best hit so far
                dMaxAreaSize = dArea;

                //dh preserve index
                iIndexBestContour = static_cast<int>(n);
            }
        }
    }

    //dh check for error
    if (iIndexBestContour < 0)
    {
        //dh error situation
        throw std::runtime_error("Failed to do calibration (no calibration ring detected [2])");
    }

    //dh measure it to get center and diameter

    //dh a center point
    cv::Point2f ptCenter;

    //dh a radius in pixels
    float fRadius;

    //dh get enclosing circle
    cv::minEnclosingCircle(vecContours[iIndexBestContour], ptCenter, fRadius);

    //dh leave with result
    return CalibrationRing( ptCenter, fRadius );
}

cv::Vec3d CameraCalibration::_sampleRingColor(const cv::Mat& cUncalibratedReferenceImage, const CalibrationRing& cRing, float fInnerRadiusRatio, float fOuterRadiusRatio )
{
    //dh calculate absolute pixel value for the inner radius of this ring
    float fInnerRadius = cRing.fOuterRadius * fInnerRadiusRatio;

    //dh calculate absolute pixel value for the outer radius of this ring
    float fOuterRadius = cRing.fOuterRadius * fOuterRadiusRatio;

    //dh a vector that sums up all color values by channel
    cv::Vec3d vecColorSum(0, 0, 0);

    //dh a counter of the number of samples we take into account
    unsigned int uSampleCount = 0;

    //dh now, transform the radius values to the overall image and respect image borders
    int iMinX = std::max(0, static_cast<int>(cRing.ptCenter.x - fOuterRadius));
    int iMaxX = std::min(cUncalibratedReferenceImage.cols - 1, static_cast<int>(cRing.ptCenter.x + fOuterRadius));
    int iMinY = std::max(0, static_cast<int>(cRing.ptCenter.y - fOuterRadius));
    int iMaxY = std::min(cUncalibratedReferenceImage.rows - 1, static_cast<int>(cRing.ptCenter.y + fOuterRadius));

    //dh iterate over rows
    for (int y = iMinY; y <= iMaxY; ++y)
    {
        //dh iterate over cols
        for (int x = iMinX; x <= iMaxX; ++x)
        {
            //dh calculate the X delta between the center point of the ring and the current x
            float fDeltaX = x - cRing.ptCenter.x;

            //dh calculate the Y delta between the center point of the ring and the current y
            float fDeltaY = y - cRing.ptCenter.y;

            //dh conver these two to a distance (polar coordinates)
            float fDistance = std::sqrt(fDeltaX * fDeltaX + fDeltaY * fDeltaY);

            //dh only if the distance is between the pixel based min and max radius this is a pixel to use.
            //dh In other words, here we check that the given pixel lies on the ring (as we do an y-x-iteration we might otherwise track the corners that are outside the ring)
            if ((fDistance >= fInnerRadius ) && ( fDistance <= fOuterRadius))
            {
                //dh pixel to take
                cv::Vec3b vecPixel = cUncalibratedReferenceImage.at<cv::Vec3b>(y, x);

                //dh ass each channel value to the sum
                vecColorSum[0] += vecPixel[0];
                vecColorSum[1] += vecPixel[1];
                vecColorSum[2] += vecPixel[2];

                //dh increment counter
                uSampleCount++;
            }
        }
    }

    //dh check for error
    if (uSampleCount == 0)
    {
        //dh error situation
        throw std::runtime_error("Failed to do calibration (no calibration ring detected [3])");
    }

    //dh leave with result
    return cv::Vec3d( vecColorSum / static_cast<double>(uSampleCount) );
}

void CameraCalibration::_buildLookupTables()
{
    //dh create the empty data objects to the lookup tables
    m_cLutBlue = cv::Mat(1, 256, CV_8UC1);
    m_cLutGreen = cv::Mat(1, 256, CV_8UC1);
    m_cLutRed = cv::Mat(1, 256, CV_8UC1);

    //dh compute the values
    for ( int i = 0; i < 256; ++i)
    {
        //dh blue channle
        double dValueBlue = static_cast<double>(i) - m_dBlackLuminance;
        dValueBlue = std::max(dValueBlue, 0.0) * m_vecWhiteBalanceGains[BLUE];
        m_cLutBlue.at<uchar>(0, i) = cv::saturate_cast<uchar>(dValueBlue);

        //dh green channel
        double dValueGreen = static_cast<double>(i) - m_dBlackLuminance;
        dValueGreen = std::max(dValueGreen, 0.0) * m_vecWhiteBalanceGains[GREEN];
        m_cLutGreen.at<uchar>(0, i) = cv::saturate_cast<uchar>(dValueGreen);

        //dh red channel
        double dValueRed = static_cast<double>(i) - m_dBlackLuminance;
        dValueRed = std::max(dValueRed, 0.0) * m_vecWhiteBalanceGains[RED];
        m_cLutRed.at<uchar>(0, i) = cv::saturate_cast<uchar>(dValueRed);
    }
}

#undef BLUE
#undef GREEN
#undef RED
