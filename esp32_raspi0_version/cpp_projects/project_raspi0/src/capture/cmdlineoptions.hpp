#ifndef _cmdlineoptions_hpp_
#define _cmdlineoptions_hpp_

#include <string>

struct commandlineoptions
{
//dh attributes

    //! the image path
    std::string strImageSource;

    //! an optional save path
    std::string strSavePath;

    //! the capture size
    unsigned int uCaptureSize;

    //! loop flag
    bool bLoop;

//dh methods
    //! parse method
    static commandlineoptions parse( int argc, char* argv[] );
};

#endif // _cmdlineoptions_hpp_
