#ifndef _cmdlineoptions_hpp_
#define _cmdlineoptions_hpp_

#include <string>
#include <optional>
#include "enums.hpp"

struct commandlineoptions
{
//dh attributes
    //! the desired operation mode
    EOperationMode eOperationMode;

    //! the image path
    std::string strImageSource;

    //! the model file name
    std::string strModelFile;

    //! the reference image file
    std::string strReferenceImageFile;

    //! an optional save path
    std::optional< std::string > strSavePath;

    //! an optional correction file (the camera calibration file)
    std::optional< std::string > strCorrectionFile;

    //! an optional camera settings file (the camera configuration file)
    std::optional< std::string > strConfigurationFile;

//dh methods
    //! parse method
    static commandlineoptions parse( int argc, char* argv[] );
};

#endif // _cmdlineoptions_hpp_
