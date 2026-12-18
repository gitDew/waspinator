#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <csignal>
#include <fstream>
#include <chrono>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "mobilenetinference.hpp"
#include "enums.hpp"
#include "cmdlineoptions.hpp"
#include "cameracalibration.hpp"
#include "imagesource.hpp"

//dh a global running flag
bool g_bRunning = true;

//dh the image size we capture images with
static const unsigned int uImageCroppedSizeX = 800;
static const unsigned int uImageCroppedSizeY = 800;

#define IMAGE_DEBUG 1

#ifdef IMAGE_DEBUG
#define DBG_SAVE_IMAGE( BASE_PATH, BASE_NAME, IMAGE ) saveImage( BASE_PATH, BASE_NAME, IMAGE );
#else
#define DBG_SAVE_IMAGE( BASE_PATH, BASE_NAME, IMAGE ) /**/
#endif // IMAGE_DEBUG

//dh kind of a dummy exception
class NoObjectFoundException {};


void signalHandler(int)
{
    //dh reset running flag
    g_bRunning = false;
}

void setSignalHandlers()
{
    // Set up signal handler
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);
}

uint64_t getEpochInMicroSeconds()
{
    //dh get epoch current time
    auto cDuration = std::chrono::steady_clock::now().time_since_epoch();

    //dh leave with microseconds resolution
    return std::chrono::duration_cast<std::chrono::microseconds>(cDuration).count();
}

void saveImage( const std::string& strBasePath, const std::string& baseName, const cv::Mat& frame )
{
    std::string imagePath = strBasePath + "/" + baseName + ".png";

    cv::imwrite(imagePath, frame);
}

void saveResult( const std::string& strBasePath, const std::string& baseName, const std::string& result )
{
    std::string textPath = strBasePath + "/" + baseName + ".txt";

    std::ofstream textFile(textPath);
    textFile << result;
    textFile.close();
}

std::string dumpResults( const std::string& strImageName, const std::vector<Detection>& vecDetections, const Timings& cTimings )
{
    //dh get result
    std::string strResult = ( ( false == vecDetections.empty() ) && ( static_cast< std::size_t >( vecDetections[0].classId ) < CLASS_NAMES.size() ) )  ? CLASS_NAMES[ vecDetections[0].classId ] : "UNKNOWN";

    //dh dump result
    std::cout << "File:" << strImageName << "| Result: " << strResult << "| Detections: " << vecDetections.size() << "| Timings: "
//              << "preprocess=" << cTimings.preprocessMs << "ms, "
//              << "inference=" << cTimings.inferenceMs << "ms, "
//              << "postprocess=" << cTimings.postprocessMs << "ms, "
              << "total=" << cTimings.totalMs << "ms";

    //dh plus dump all detection details
    for (const auto& cDetection : vecDetections)
    {
        std::cout << " |" << CLASS_NAMES[cDetection.classId] << ": "
                  << (cDetection.confidence * 100);
//                  << "% @ ["
//                  << cDetection.x1 << ", " << cDetection.y1 << ", " << cDetection.x2 << ", " << cDetection.y2 << "]";
    }

    //dh finalize line
    std::cout << std::endl;

    //dh leave with result
    return strResult;
}

void cropImage( /* inout */ cv::Mat& cImage, int iWidth, int iHeight )
{
    //dh calculate the x coordinate of the region of interest part
    int iStartX = (cImage.cols - iWidth) / 2;

    //dh calculate the y coordinate of the region of interest part
    int iStartY = (cImage.rows - iHeight) / 2;

    //dh define roi
    cv::Rect cRoi(iStartX, iStartY, iWidth, iHeight);

    //dh a cropped image
    cv::Mat cImageCropped;

    //dh crop image
    cImage(cRoi).copyTo(cImageCropped);

    //dh copy back
    cImage = cImageCropped;
}

void prepareForInference( /* inout */ cv::Mat& cImageBGR, const cv::Mat& cImageReferenceCroppedGray, const std::string& strBasePath, const std::string& strBaseName )
{
    //dh ---- 1. crop image to remove the disturbing walls and only see the floor ----

    //dh crop image
    cropImage( cImageBGR, uImageCroppedSizeX, uImageCroppedSizeY );

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_1_cropped_current_image", cImageBGR );

    //dh ---- 2. generate a black/white difference image between the current image and the reference image ----

    //dh a grayscale image
    cv::Mat cImageGray;

    //dh convert the image to a grayscale version
    cv::cvtColor(cImageBGR, cImageGray, cv::COLOR_BGR2GRAY);

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_2a_gray_current_image", cImageGray );
DBG_SAVE_IMAGE( strBasePath, strBaseName + "_2b_gray_reference_image", cImageReferenceCroppedGray );

    //dh a difference image
    cv::Mat cDifferenceImage;

    //dh create a diff image
    cv::absdiff( cImageReferenceCroppedGray, cImageGray, cDifferenceImage );

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_3_diff_image", cDifferenceImage );

    //dh a black white difference image
    cv::Mat cBlackWhiteDifferenceImage;

    //dh convert diff image to a black/white difference version
    cv::threshold(cDifferenceImage, cBlackWhiteDifferenceImage, /* threshold*/ 30, 255, cv::THRESH_BINARY);

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_4_binary_diff", cBlackWhiteDifferenceImage );

    //dh ---- 3. find all contours in the b/w image ----

    //dh a vector of contours
    std::vector<std::vector<cv::Point>> vecContours;

    //dh find the contours of the difference image
    cv::findContours(cBlackWhiteDifferenceImage, vecContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    //dh if we find nothing, then there is no object in the image
    if (true == vecContours.empty())
    {
        //dh throw to leave quickly
        throw NoObjectFoundException();
    }

    //dh ---- 4. get biggest of them ----

    //dh find the biggest contour of them all
    double dMaxArea = 0.0;
    int iLargestContourIdx = -1;

    //dh iterate over all contours in the vector
    for (std::size_t n = 0; n < vecContours.size(); ++n)
    {
        //dh calculate area of this contour
        double dArea = cv::contourArea(vecContours[n]);

        //dh take biggest
        if (dArea > dMaxArea)
        {
            //dh this is it
            dMaxArea = dArea;

            //dh preserve the vector index of this
            iLargestContourIdx = static_cast<int>(n);
        }
    }

    //dh check if we have one found
    if (iLargestContourIdx < 0)
    {
        //dh nor contour with relevant area found, so bail out for this loop
        throw NoObjectFoundException();
    }

    //dh we habe the one biggest are if we are here

    //dh calculate the center of this area

    //dh a moments structure
    cv::Moments cMoments = cv::moments(vecContours[iLargestContourIdx]);

    //dh if nothing found...
    if (cMoments.m00 == 0)
    {
        //dh ... bail out
        throw NoObjectFoundException();
    }

    //dh we have the center point of the area if we are here
    cv::Point2f cCenter( static_cast<float>( cMoments.m10 / cMoments.m00 ), static_cast<float>( cMoments.m01 / cMoments.m00 ) );

    // Define the 384x384 bounding box around the center
    const int boxSize = 384;
    const int halfBox = boxSize / 2;

    //dh define x and y
    int x = static_cast<int>(cCenter.x) - halfBox;
    int y = static_cast<int>(cCenter.y) - halfBox;

    //dh limit to image boundaries
    x = std::max(0, std::min(x, cImageBGR.cols - boxSize));
    y = std::max(0, std::min(y, cImageBGR.rows - boxSize));

    //dh check for resulting box smaller than desired size
    int roiWidth = std::min(boxSize, cImageBGR.cols - x);
    int roiHeight = std::min(boxSize, cImageBGR.rows - y);

    //dh the region of intereset rect
    cv::Rect cRoiRect(x, y, roiWidth, roiHeight);

    //dh a cropped region image
    cv::Mat cCroppedRegion;

    //dh store this
    cImageBGR(cRoiRect).copyTo(cCroppedRegion);

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_5_cropped_region", cCroppedRegion );

    // Scale down to 128x128
    cv::resize(cCroppedRegion, cImageBGR, cv::Size(128, 128), 0, 0, cv::INTER_AREA);

DBG_SAVE_IMAGE( strBasePath, strBaseName + "_6_final_uncalibrated_inference_image", cImageBGR );
}

void inference( const std::shared_ptr< ImageSource >& pImageSource, const std::string& strSavePath, const std::shared_ptr< MobileNetInference >& pInference, const std::shared_ptr< CameraCalibration >& pCameraCalibration, const cv::Mat& cReferenceImageCroppedGray )
{
    // Camera capture mode
    std::cout << "Starting capture... Press Ctrl+C to stop." << std::endl;

    //dh loop
    while ( true == g_bRunning )
    {
uint64_t cStartTime = getEpochInMicroSeconds();

        try
        {
            //dh an image buffer
            cv::Mat cImageBGR;

            //dh tell whats going on
            std::cout << "Taking image ... ";

            //dh get an image
            pImageSource->capture( cImageBGR );

            //dh define the base name of the image to save now
            std::string strImageName = std::to_string( getEpochInMicroSeconds() );

            //dh save image if path given
            if ( false == strSavePath.empty() )
            {
                //dh save it
                saveImage( strSavePath, strImageName, cImageBGR );
            }

DBG_SAVE_IMAGE( strSavePath, strImageName + "_0_original_current_image", cImageBGR );

            //dh prepare image for inference
            prepareForInference( cImageBGR, cReferenceImageCroppedGray, strSavePath, strImageName );

DBG_SAVE_IMAGE( strSavePath, strImageName + "_1_preprepared_current_image", cImageBGR );

            //dh correct image if given
            if ( nullptr != pCameraCalibration )
            {
                //dh correct
                pCameraCalibration->apply( cImageBGR );

DBG_SAVE_IMAGE( strSavePath, strImageName + "_7_final_calibrated_current_image", cImageBGR );
            }

            //dh another image buffer
            cv::Mat cImageRGB;

            //dh convert image to RGB
            cv::cvtColor(cImageBGR, cImageRGB, cv::COLOR_BGR2RGB);

            //dh check sizes
            if ( ( cImageRGB.cols != pInference->getInputWidth() ) || ( cImageRGB.rows != pInference->getInputHeight() ) )
            {
                //dh error situation
                throw std::runtime_error( "Input image does not match the needed inference image size" );
            }

            //dh inference
            auto [vecDetections, cTimings] = pInference->run(cImageRGB);

            //dh dump the results
            std::string strResult = dumpResults( strImageName, vecDetections, cTimings );

            //dh save image if path given
            if ( false == strSavePath.empty() )
            {
                //dh save it
                saveResult( strSavePath, strImageName, strResult );
            }
        }
        catch ( const NoObjectFoundException& ex )
        {
            //dh error in postprocessing
            std::cout << "Nothing relevant detected" << std::endl;
        }

uint64_t cEndTime = getEpochInMicroSeconds();
std::cout << "Loop delay: " << cEndTime - cStartTime << "ms\n";
    }
}

void calibrate( const std::shared_ptr< ImageSource >& pImageSource, const std::string& strCalibrationFile )
{
    //dh an image buffer
    cv::Mat cImageBGR;

    //dh capture an image using read() instead of >> for better error handling
    pImageSource->capture( cImageBGR );

    //dh crop this
    cropImage( cImageBGR, uImageCroppedSizeX, uImageCroppedSizeY );

    //dh calibrate
    CameraCalibration::calibrate( cImageBGR, strCalibrationFile );
}

void reference( const std::shared_ptr< ImageSource >& pImageSource, const std::string& strReferenceFile )
{
    //dh an image buffer
    cv::Mat cImageBGR;

    //dh capture an image using read() instead of >> for better error handling
    pImageSource->capture( cImageBGR );

    //dh and write this
    cv::imwrite( strReferenceFile, cImageBGR );
}

cv::Mat readReferenceImage( const std::string& strReferenceFile, const std::shared_ptr< CameraCalibration >& pCameraCalibration )
{
    //dh read reference file
    cv::Mat cReferenceImageBGR = cv::imread( strReferenceFile );

    //dh check for error
    if ( true == cReferenceImageBGR.empty() )
    {
        //dh error situation
        throw std::runtime_error( "Failed to read reference image" );
    }

    //dh crop this
    cropImage( cReferenceImageBGR, uImageCroppedSizeX, uImageCroppedSizeY );

    //dh do NOT calibrate it!

    // a gray version of the image
    cv::Mat cReferenceImageCroppedGray;

    //dh convert it
    cv::cvtColor(cReferenceImageBGR, cReferenceImageCroppedGray, cv::COLOR_BGR2GRAY);

    //dh check
    assert( uImageCroppedSizeX == cReferenceImageCroppedGray.cols );
    assert( uImageCroppedSizeY == cReferenceImageCroppedGray.rows );

    //dh leave with result
    return cReferenceImageCroppedGray;
}


int main(int argc, char* argv[])
{
    //dh parse the command line options
    auto cOptions = commandlineoptions::parse( argc, argv );

    //dh set the signal handlers
    setSignalHandlers();

    try
    {
        //dh desired capture size
        static const unsigned int uCaptureSizeX = 1280;
        static const unsigned int uCaptureSizeY = 1280;

        //dh get image source
        auto pImageSource = ImageSource::create( cOptions.strImageSource, uCaptureSizeX, uCaptureSizeY, ( true == cOptions.strConfigurationFile.has_value() ) ? cOptions.strConfigurationFile.value() : "" );

        //dh by operation
        if ( EOperationMode::Calibration == cOptions.eOperationMode )
        {
            //dh calibration mode
            calibrate( pImageSource, cOptions.strCorrectionFile.value() );

            //dh done
            return 0;
        }

        //dh by operation
        if ( EOperationMode::Reference == cOptions.eOperationMode )
        {
            //dh calibration mode
            reference( pImageSource, cOptions.strReferenceImageFile );

            //dh done
            return 0;
        }

        //dh a ptr to a camera calibration instance
        std::shared_ptr< CameraCalibration > pCameraCalibration;

        //dh do we have a correction file
        if ( true == cOptions.strCorrectionFile.has_value() )
        {
            //dh instantiate it
            pCameraCalibration = std::make_shared< CameraCalibration >( cOptions.strCorrectionFile.value() );
        }

        //dh get reference image
        auto cReferenceImageCroppedGray = readReferenceImage( cOptions.strReferenceImageFile, pCameraCalibration );

        //dh either image inference or camera inference

        //dh create model
        auto pInference = std::make_shared< MobileNetInference >( cOptions.strModelFile );
        
        //dh by parameter
        if ( EOperationMode::Inference == cOptions.eOperationMode )
        {
            //dh inference camera
            inference( pImageSource, ( true == cOptions.strSavePath.has_value() ) ? cOptions.strSavePath.value() : "", pInference, pCameraCalibration, cReferenceImageCroppedGray );
        }
    }
    catch (const std::exception& e)
    {
        //dh error situation
        std::cerr << "Error: " << e.what() << std::endl;

        //dh leave with error
        return 1;
    }
    
    //dh success if we are here
    return 0;
}
