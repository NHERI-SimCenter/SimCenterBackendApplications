#include <curl/curl.h>
#include <iostream>
#include <string.h>
#include <sstream>
#include <stdlib.h>
#include <stdio.h>

static 
size_t write_data(void *ptr, size_t size, size_t nmemb, void *stream)
{
  size_t written = fwrite(ptr, size, nmemb, (FILE *)stream);
  return written;
}


/*
 * function to call TU database to obtain experimental test data
 */


int 
callHighRise_TPU(const char *alpha,   
		const char *breadthDepth, 
		const char *depthHeight, 
		int incidenceAngle,
		const char *outputFilename)
{

  curl_global_init(CURL_GLOBAL_ALL);

  CURLcode ret;
  CURL *hnd;
  struct curl_slist *slist1;

  slist1 = NULL;

  //
  // create url
  //
  // TPU database moved; files now at e.g.
  // "https://minio.wind.arch.t-kougei.ac.jp/web/media/case/T111_4/time_series_of_point_wind_pressure_10.mat"
  // case id: T + breadthDepth code + depthHeight code + _ + alpha code
  char url[256];
  strcpy(url,"https://minio.wind.arch.t-kougei.ac.jp/web/media/case/T");

  if (strcmp(breadthDepth,"1:1") == 0)
    strcat(url,"11");
  else if (strcmp(breadthDepth,"2:1") == 0)
    strcat(url,"21");
  else
    strcat(url,"31");

  if (strcmp(depthHeight,"1:1") == 0)
    strcat(url, "1");
  else if (strcmp(depthHeight, "1:2") == 0)
    strcat(url, "2");
  else if (strcmp(depthHeight, "1:3") == 0)
    strcat(url, "3");
  else if (strcmp(depthHeight, "1:4") == 0)
    strcat(url, "4");
  else if (strcmp(depthHeight, "1:5") == 0)
    strcat(url, "5");
  else {
    std::cerr << "Unknown depth/height : " << depthHeight << "\n";
    return -2;
  }
  
  if (strcmp(alpha,  "1/4") == 0)
    strcat(url, "_4");
  else
    strcat(url, "_6");
  
  // incidence angle (wind direction), 0 to 90 in 5 degree steps
  // NOTE: square plan cases (breadth:depth 1:1) only have 0 to 50 on the server
  if (incidenceAngle >= 0 && incidenceAngle <= 90 && incidenceAngle % 5 == 0) {
    char angleString[16];
    snprintf(angleString, sizeof(angleString), "%d", incidenceAngle);
    strcat(url,"/time_series_of_point_wind_pressure_");
    strcat(url,angleString);
  } else {
    std::cerr << "Unknown incidence angle : " << incidenceAngle << "\n";
    return -3;
  }

  strcat(url,".mat");


  std::cerr << url << "\n";
  
  //
  // set curl options
  //
  
  hnd = curl_easy_init();
  curl_easy_setopt(hnd, CURLOPT_URL, url);
  curl_easy_setopt(hnd, CURLOPT_NOPROGRESS, 1L);
  curl_easy_setopt(hnd, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(hnd, CURLOPT_FAILONERROR, 1L);  // 404 etc -> error, not an html/xml page saved as .mat
    
  /*
  curl_easy_setopt(hnd, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)326);
  curl_easy_setopt(hnd, CURLOPT_USERAGENT, "curl/7.54.0");
  curl_easy_setopt(hnd, CURLOPT_HTTPHEADER, slist1);
  curl_easy_setopt(hnd, CURLOPT_MAXREDIRS, 50L);
  curl_easy_setopt(hnd, CURLOPT_HTTP_VERSION, (long)CURL_HTTP_VERSION_2TLS);
  curl_easy_setopt(hnd, CURLOPT_COOKIEJAR, "compressed");
  curl_easy_setopt(hnd, CURLOPT_CUSTOMREQUEST, "POST");
  curl_easy_setopt(hnd, CURLOPT_TCP_KEEPALIVE, 1L);
  */

  //
  // store the output data in a file
  //

  FILE *pagefile = fopen(outputFilename, "wb");
  if(pagefile) {
    curl_easy_setopt(hnd, CURLOPT_WRITEFUNCTION, write_data);
    curl_easy_setopt(hnd, CURLOPT_WRITEDATA, pagefile);
  } else {
      std::cerr << "Could not open file: " << outputFilename << "\n";
      return -4;
  }

  //
  // go get data
  //
  
  ret = curl_easy_perform(hnd);

  if (ret != CURLE_OK) {
    const char *str = curl_easy_strerror(ret);
    std::cerr <<  "tpuCall FAILED: " << str << " URL: " << url << "\n";
    fclose(pagefile);
    curl_easy_cleanup(hnd);
    return -1;
  }

  fclose(pagefile);

  curl_easy_cleanup(hnd);
  hnd = NULL;
  curl_slist_free_all(slist1);
  slist1 = NULL;

  return (int)ret;
}
		 

#ifdef _TESTIT

//
// example main:
//

int main(int argc, char *argv[])
{
  return callHighRise_TPU("1/4","2:1","1:3",10,"test.mat");
}

#endif


