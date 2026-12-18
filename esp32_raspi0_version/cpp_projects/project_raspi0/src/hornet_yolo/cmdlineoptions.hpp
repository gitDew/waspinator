#ifndef _cmdlineoptions_hpp_
#define _cmdlineoptions_hpp_

#include <string>
#include <optional>

struct commandlineoptions
{
//dh attributes

    //! the image path
    std::string strImageSource;

    //! the model file name
    std::string strModelFile;

    //! an optional save path
    std::optional< std::string > strSavePath;

//dh methods
    //! parse method
    static commandlineoptions parse( int argc, char* argv[] );
};

#endif // _cmdlineoptions_hpp_
