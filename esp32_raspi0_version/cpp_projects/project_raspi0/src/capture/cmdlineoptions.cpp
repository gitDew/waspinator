#include <iostream>
#include <filesystem>
#include <boost/program_options/parsers.hpp>
#include <boost/program_options/variables_map.hpp>
#include <boost/program_options/options_description.hpp>
#include "cmdlineoptions.hpp"
#include "version.hpp"

static void _writeHelp( const boost::program_options::options_description& cDescription )
{
    std::cout << std::endl << cDescription << std::endl;
}

commandlineoptions commandlineoptions::parse( int argc, char* argv[] )
{
    try
    {
        //dh an option list
        boost::program_options::options_description cOptions( "Command Line Parameters" );

        //dh add the following possible command line parameters to the program
        cOptions.add_options()
            ( "help,h", "Print this help page and exit" )
            ( "source,s", boost::program_options::value< std::string >(), "An image source to use. Either something like [cam:0] (with 0 == camera id) or something like [path:/blub] with blub being the absolute or relative path to images" )
            ( "save", boost::program_options::value< std::string >(), "The path where to save captured camera images and results" )
            ( "size", boost::program_options::value< unsigned int >(), "The image capture size (used for X and Y)" )
            ( "loop", "If set the capture process loops until Ctrl + C is pressed. Otherwise a single image is taken" )
            ( "version,v", "Show version information and exit" );

        //dh a variable map for the options
        boost::program_options::variables_map cVariablesMap;

        //dh parse the command line into this map
        boost::program_options::store( boost::program_options::parse_command_line( argc, argv, cOptions ), cVariablesMap );

        //dh no idea what this call does. But the boost examples state to do so...
        boost::program_options::notify( cVariablesMap );

        //dh help needed?
        if ( 0 != cVariablesMap.count( "help" ) )
        {
            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }

        //dh version needed?
        if ( 0 != cVariablesMap.count( "version" ) )
        {
            //dh output version
            std::cout << "hornet v:" << version::strVersion << '\n' << std::endl;

            //dh leave with ok
            exit( 0 );
        }

        //dh a result instance
        commandlineoptions cResult;

        //dh check for given source
        if ( 0 == cVariablesMap.count( "source" ) )
        {
            //dh dump error
            std::cerr << "ERROR: Missing --source of images\n" << std::endl;

            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }
        else
        {
            //dh get image path
            cResult.strImageSource = cVariablesMap[ "source" ].as< std::string >();
        }

        //dh try to get the save path
        if ( ( 0 == cVariablesMap.count( "save" ) ) || ( false == std::filesystem::is_directory( cVariablesMap["save"].as< std::string >() ) ) )
        {
            //dh dump error
            std::cerr << "ERROR: Save path not set or is not an existing directory\n" << std::endl;

            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }
        else
        {
            //dh the save path
            cResult.strSavePath = cVariablesMap["save"].as< std::string >();
        }

        //dh check for calibration mode
        if ( 0 == cVariablesMap.count( "size" ) )
        {
            //dh dump error
            std::cerr << "ERROR: Missing image size\n" << std::endl;

            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }
        else
        {
            //dh set it
            cResult.uCaptureSize = cVariablesMap["size"].as< unsigned int >();
        }

        //dh check for calibration mode
        cResult.bLoop = ( 0 != cVariablesMap.count( "loop" ) );

        //dh parsing done
        return cResult;
    }
    catch ( const boost::program_options::error& e )
    {
        //dh output error text
        std::cerr << e.what() << std::endl;

        //dh leave the programm with error indication
        exit( -1 );
    }
}
