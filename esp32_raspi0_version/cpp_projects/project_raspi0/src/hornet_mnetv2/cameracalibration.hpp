#ifndef _cameracalibration_hpp_
#define _cameracalibration_hpp_

#include <opencv2/opencv.hpp>

class CameraCalibration
{
//dh private subclasses
private:
    //dh helper class for the calibration ring
    struct CalibrationRing
    {
        //dh ctor
        CalibrationRing( const cv::Point2f& p_ptCenter, float p_fOuterRadius )
            : ptCenter( p_ptCenter )
            , fOuterRadius( p_fOuterRadius )
        {
        }

        //dh  the detected center point of the ring in the image
        cv::Point2f ptCenter;

        //dh and the radius in pixels of the outer black shape
        float fOuterRadius;
    };

    //dh ctor, dtor
public:
    //! default ctor that takes the file name of the calibration data
    CameraCalibration( const std::string& strCalibrationFile );

    //dh attributes
private:
    //! The white balance gains for each channel (BGR order)
    cv::Vec3d m_vecWhiteBalanceGains;
    
    //! The black point luminance value
    double m_dBlackLuminance;

    //! a lookup table for color correction for the blue channel
    cv::Mat m_cLutBlue;

    //! a lookup table for color correction for the green channel
    cv::Mat m_cLutGreen;

    //! a lookup table for color correction for the red channel
    cv::Mat m_cLutRed;
    
    //dh methods
public:
    //! method to apply the calibration to an arbitrary image
    void apply( /* inout */ cv::Mat& cImage );

    //! method to do a calibration against a reference image
    static void calibrate( const cv::Mat& cUncalibratedReferenceImage, const std::string& strCalibrationFile );

private:
    //! Helper method to build the lookup tables from calibration parameters
    void _buildLookupTables();

    //! helper method to detect the calibration ring in the image
    static CalibrationRing _detectCalibrationRing(const cv::Mat& cImageBGR );

    //! get the arithmetic middle of the color of the desired ring of the calibration ring image
    static cv::Vec3d _sampleRingColor( const cv::Mat& cUncalibratedReferenceImage, const CalibrationRing& cRing, float fInnerRadiusRatio, float fOuterRadiusRatio);
};




#endif // _cameracalibration_hpp_
