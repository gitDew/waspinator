#include <iostream>
#include <string>
#include <cmath>
#include <csignal>
#include <chrono>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "cmdlineoptions.hpp"
#include "imagesource.hpp"

//dh a global running flag
bool g_bRunning = true;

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

void capture( const std::shared_ptr< ImageSource >& pImageSource, const std::string& strSavePath, bool bLoop )
{
    //dh text is by mode
    if ( true == bLoop )
    {
        // Camera capture mode
        std::cout << "Starting capture... Press Ctrl+C to stop." << std::endl;
    }
    else
    {
        // Camera capture mode
        std::cout << "Starting capture of a single image..." << std::endl;
    }

    //dh loop
    while ( true == g_bRunning )
    {
        //dh an image buffer
        cv::Mat cImageBGR;

        //dh tell whats going on
        std::cout << "Taking image ... ";

        //dh get an image
        pImageSource->capture( cImageBGR );

        //dh define the base name of the image to save now
        std::string strImageName = std::to_string( getEpochInMicroSeconds() );

        //dh save it
        saveImage( strSavePath, strImageName, cImageBGR );

        // Camera capture mode
        std::cout << "Saved image as " << strImageName << std::endl;

        //dh loop on
        if ( false == bLoop )
        {
            //dh stop now
            g_bRunning = false;
        }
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
        //dh get image source
        auto pImageSource = ImageSource::create( cOptions.strImageSource, cOptions.uCaptureSize, cOptions.uCaptureSize, "" );

        //dh calibration mode
        capture( pImageSource, cOptions.strSavePath, cOptions.bLoop );

        //dh done
        return 0;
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
