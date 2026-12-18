#include <regex>
#include <boost/lexical_cast.hpp>
#include "imagesourcecamera.hpp"
#include "imagesourceimage.hpp"

std::shared_ptr< ImageSource > ImageSource::create(const std::string& strImageSource, unsigned int uCaptureSizeX, unsigned int uCaptureSizeY, const std::string& strConfigFilePath )
{
    //dh obtain source
    auto prSource = _parse( strImageSource );

    //dh inference camera?
    if ( ESource::Camera == prSource.first )
    {
        //dh create a camera object
        return std::shared_ptr< ImageSource >( new ImageSourceCamera( boost::lexical_cast< unsigned int >( prSource.second ), uCaptureSizeX, uCaptureSizeY, strConfigFilePath ) );
    }
    else
    {
        //dh create a camera object
        return std::shared_ptr< ImageSource >( new ImageSourceImage( prSource.second, uCaptureSizeX, uCaptureSizeY ) );
    }
}

std::pair< ImageSource::ESource, std::string > ImageSource::_parse( const std::string& strSourceIdentifier )
{
    //dh a regex
    static std::regex cRegex( "^([^:]+):([^:]+)$");

    //dh apply regex
    std::smatch cMatch;

    //dh apply regex
    if ( true == std::regex_match( strSourceIdentifier, cMatch, cRegex ) )
    {
        //dh check matches
        if ( 3 != cMatch.size() )
        {
            //dh error situation
            throw std::runtime_error( "invalid image source identifier provided" );
        }

        //dh take the elements
        std::string strSource = cMatch[ 1 ];
        std::string strIdentifier = cMatch[ 2 ];

        //dh check source
        if ( ( "path" != strSource ) && ( "cam" != strSource ) )
        {
            //dh error situation
            throw std::runtime_error( "invalid image source identifier provided" );
        }

        //dh define source
        ESource eSource = ( "cam" == strSource ) ? ESource::Camera : ESource::Images;

        //dh in case the source is a camera, the identifier must be numeric
        if ( ( ESource::Camera == eSource ) && ( std::string::npos != strIdentifier.find_first_not_of( "0123456789" ) ) )
        {
            //dh error situation
            throw std::runtime_error( "invalid image source identifier provided" );
        }

        //dh success if we are here
        return std::make_pair( eSource, strIdentifier );
    }

    //dh error situation
    throw std::runtime_error( "invalid image source identifier provided" );
}
