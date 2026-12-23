The libjpeg API headers of libjpeg-turbo 3.2.1 (jpeglib.h, jconfig.h, jmorecfg.h, jerror.h) with its licence
(LICENSE.md, README.ijg), so the engine can build against a system libjpeg.so.8 that comes without its development
headers. The libjpeg 8 API is the same across libjpeg-turbo 2.x and 3.x; `jpeg_CreateDecompress` checks the struct
size against the library's at run time.
