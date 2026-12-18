#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <csignal>
#include <fstream>
#include <chrono>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include "yoloinference.hpp"
#include "cmdlineoptions.hpp"
#include "imagesource.hpp"

//dh a global running flag
bool g_bRunning = true;

//#define IMAGE_DEBUG 1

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

void inference( const std::shared_ptr< ImageSource >& pImageSource, const std::string& strSavePath, const std::shared_ptr< YoloInference >& pInference )
{
    // Camera capture mode
    std::cout << "Starting sequential capture... Press Ctrl+C to stop." << std::endl;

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

            //dh do the inference
            auto [vecDetections, cTimings] = pInference->run(cImageBGR);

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
        std::cout << "Loop delay: " << (cEndTime - cStartTime) / 1000.0 << "ms\n";
    }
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
        static const unsigned int uCaptureSizeX = 640;
        static const unsigned int uCaptureSizeY = 640;

        //dh get image source
        auto pImageSource = ImageSource::create( cOptions.strImageSource, uCaptureSizeX, uCaptureSizeY, "" );

        //dh inference instance
        auto pInference = std::make_shared< YoloInference >( cOptions.strModelFile );
        
        //dh get the save path
        std::string strSavePath = ( true == cOptions.strSavePath.has_value() ) ? cOptions.strSavePath.value() : "";

        // Sequential inference (original behavior, updated for OPT-6)
        inference( pImageSource, strSavePath, pInference );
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
