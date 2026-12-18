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
            ( "calibration", boost::program_options::value< std::string >(), "Starts the camera calibration process and ends then. [arg] = Path to the calibration file to write" )
            ( "reference", boost::program_options::value< std::string >(), "Take a reference image with empty chamber and ends then. [arg] = Path to the reference image file to write" )
            ( "model,m", boost::program_options::value< std::string >(), "The path to the model file" )
            ( "source,s", boost::program_options::value< std::string >(), "An image source to use. Either something like [cam:0] (with 0 == camera id) or something like [path:/blub] with blub being the absolute or relative path to images" )
            ( "correctionfile", boost::program_options::value< std::string >(), "The path to a precreated image correction file that has been precreated (by --calibration). If given captured images will be corrected" )
            ( "configfile,c", boost::program_options::value< std::string >(), "The path to a configuration file that containes a camera configuration. If given camera will be preset first" )
            ( "referencefile,r", boost::program_options::value< std::string >(), "The path to a precreated reference image file that has been precreated (by --reference) (only needed for mnetv2)" )
            ( "save", boost::program_options::value< std::string >(), "The path where to save captured camera images and results" )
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

        //dh try to get the config file
        if ( 1 == cVariablesMap.count( "configfile" ) )
        {
            if ( false == std::filesystem::exists( cVariablesMap["configfile"].as< std::string >() ) )
            {
                //dh dump error
                std::cerr << "ERROR: Configuration file is not an existing file\n" << std::endl;

                //dh just show this
                _writeHelp( cOptions );

                //dh leave with ok
                exit( 0 );
            }
            else
            {
                //dh take it
                cResult.strConfigurationFile = cVariablesMap["configfile"].as< std::string >();
            }
        }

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
            //dh ok, image inference requested
            cResult.eOperationMode = EOperationMode::Inference;

            //dh get image path
            cResult.strImageSource = cVariablesMap[ "source" ].as< std::string >();
        }

        //dh check for calibration mode
        if ( cVariablesMap.count( "calibration" ) )
        {
            //dh yes

            //dh set mode
            cResult.eOperationMode = EOperationMode::Calibration;

            //dh set reference image file name
            cResult.strCorrectionFile = cVariablesMap[ "calibration" ].as< std::string >();

            //dh success if we are here
            return cResult;
        }

        //dh check for calibration mode
        if ( 0!= cVariablesMap.count( "reference" ) )
        {
            //dh yes

            //dh set mode
            cResult.eOperationMode = EOperationMode::Reference;

            //dh set reference image file name
            cResult.strReferenceImageFile = cVariablesMap[ "reference" ].as< std::string >();

            //dh success if we are here
            return cResult;
        }

        //dh try to get the save path
        if ( 1 == cVariablesMap.count( "save" ) )
        {
            if ( false == std::filesystem::is_directory( cVariablesMap["save"].as< std::string >() ) )
            {
                //dh dump error
                std::cerr << "ERROR: Save path is not an existing directory\n" << std::endl;

                //dh just show this
                _writeHelp( cOptions );

                //dh leave with ok
                exit( 0 );
            }
            else
            {
                //dh take it
                cResult.strSavePath = cVariablesMap["save"].as< std::string >();
            }
        }

        //dh try to get the model
        if ( ( 0 == cVariablesMap.count( "model" ) ) || ( false == std::filesystem::exists( cVariablesMap["model"].as< std::string >() ) ) )
        {
            //dh dump error
            std::cerr << "ERROR: Missing or invalid path to model defined\n" << std::endl;

            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }
        else
        {
            //dh set file
            cResult.strModelFile = cVariablesMap[ "model" ].as< std::string >();
        }

        //dh try to get the reference file
        if ( ( 0 == cVariablesMap.count( "referencefile" ) ) || ( false == std::filesystem::exists( cVariablesMap["referencefile"].as< std::string >() )) )
        {
            //dh dump error
            std::cerr << "ERROR: Missing path to reference file\n" << std::endl;

            //dh just show this
            _writeHelp( cOptions );

            //dh leave with ok
            exit( 0 );
        }
        else
        {
            //dh set file
            cResult.strReferenceImageFile = cVariablesMap[ "referencefile" ].as< std::string >();
        }

        //dh try to get the correction file
        if ( 1 == cVariablesMap.count( "correctionfile" ) )
        {
            if ( false == std::filesystem::exists( cVariablesMap["correctionfile"].as< std::string >() ) )
            {
                //dh dump error
                std::cerr << "ERROR: Correction file is not an existing file\n" << std::endl;

                //dh just show this
                _writeHelp( cOptions );

                //dh leave with ok
                exit( 0 );
            }
            else
            {
                //dh take it
                cResult.strCorrectionFile = cVariablesMap["correctionfile"].as< std::string >();
            }
        }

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
