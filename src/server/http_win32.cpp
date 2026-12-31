#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "src/server/http.h"
#include "src/server/json.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>



namespace moksha::http {

namespace {
struct WsaInit { WsaInit() noexcept { WSADATA w; WSAStartup(MAKEWORD(2,2), &w);} ~WsaInit() noexcept { WSACleanup(); } };
static WsaInit g_wsa;
static bool set_timeouts(SOCKET fd, int seconds) noexcept { DWORD ms=(DWORD)(seconds*1000); return setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,(const char*)&ms,sizeof(ms))==0 && setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,(const char*)&ms,sizeof(ms))==0; }
static bool ieq(const char* a,const char* b,size_t len) noexcept { for(size_t i=0;i<len;++i){ char ca=a[i],cb=b[i]; if(ca>='A'&&ca<='Z')ca=(char)(ca-'A'+'a'); if(cb>='A'&&cb<='Z')cb=(char)(cb-'A'+'a'); if(ca!=cb) return false;} return true; }
static bool starts_with_ci(const char* s,size_t s_len,const char* prefix,size_t p_len) noexcept { return s_len>=p_len && ieq(s,prefix,p_len); }
static const char* find_sub(const char* hay,size_t hay_len,const char* needle,size_t n_len) noexcept { if(n_len==0||hay_len<n_len) return nullptr; for(size_t i=0;i+n_len<=hay_len;++i){ if(std::memcmp(hay+i,needle,n_len)==0) return hay+i;} return nullptr; }
static void trim_ws(const char** begin,const char** end) noexcept { while(*begin<*end && (**begin==' '||**begin=='\t'||**begin=='\r'||**begin=='\n')) ++(*begin); while(*end>*begin && ((*end)[-1]==' '||(*end)[-1]=='\t'||(*end)[-1]=='\r'||(*end)[-1]=='\n')) --(*end); }
static bool raw_send(SOCKET fd, const char* data, size_t len) noexcept { size_t off=0; while(off<len){ int n=::send(fd,data+off,(int)(len-off),0); if(n<=0) return false; off+=(size_t)n;} return true; }
}

const char* status_text(int status) noexcept { switch(status){ case 200:return "OK"; case 400:return "Bad Request"; case 401:return "Unauthorized"; case 404:return "Not Found"; case 405:return "Method Not Allowed"; case 413:return "Payload Too Large"; case 500:return "Internal Server Error"; case 501:return "Not Implemented"; default:return "OK"; } }

bool Server::listen(const ServerConfig& cfg, char* err, size_t err_cap) noexcept {
    (void)g_wsa; SOCKET fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd==INVALID_SOCKET){ if(err&&err_cap) std::snprintf(err,err_cap,"socket() failed"); return false; }
    BOOL yes=TRUE; setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,(const char*)&yes,sizeof(yes));
    sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(cfg.port);
    if (cfg.host && std::strcmp(cfg.host,"0.0.0.0")!=0) inet_pton(AF_INET,cfg.host,&addr.sin_addr); else addr.sin_addr.s_addr=htonl(INADDR_ANY);
    if (::bind(fd,(sockaddr*)&addr,sizeof(addr))!=0){ if(err&&err_cap) std::snprintf(err,err_cap,"bind() failed"); closesocket(fd); return false; }
    if (::listen(fd,cfg.backlog)!=0){ if(err&&err_cap) std::snprintf(err,err_cap,"listen() failed"); closesocket(fd); return false; }
    sockaddr_in bound{}; int blen=sizeof(bound); if(getsockname(fd,(sockaddr*)&bound,&blen)==0) bound_port_=ntohs(bound.sin_port); else bound_port_=cfg.port;
    listen_fd_=(int)fd; listening_=true; return true;
}
void Server::stop() noexcept { if(listen_fd_!=-1){ closesocket((SOCKET)listen_fd_); listen_fd_=-1;} listening_=false; }
int Server::accept_client() noexcept { if(listen_fd_==-1) return -1; SOCKET c=::accept((SOCKET)listen_fd_,nullptr,nullptr); if(c==INVALID_SOCKET) return -1; set_timeouts(c,120); return (int)c; }

int Server::read_request(int fd, Request* out, char* err, size_t err_cap) noexcept {
    if(!out) return 0;
    *out=Request{};
    const size_t cap=kMaxRequestBytes+8192;
    out->owned=(char*)std::malloc(cap);
    if(!out->owned){ if(err&&err_cap) std::snprintf(err,err_cap,"oom"); return 0; }
    size_t len=0; SOCKET s=(SOCKET)fd;
    while(len+1<cap){ int n=::recv(s,out->owned+len,(int)(cap-1-len),0); if(n<=0) break; len+=(size_t)n;
        const char* hdr_end=find_sub(out->owned,len,"\r\n\r\n",4); if(!hdr_end) continue;
        size_t hdr_len=(size_t)(hdr_end-out->owned)+4; size_t content_len=0; const char* p=out->owned;
        while(p+2 < out->owned+hdr_len){ const char* e=find_sub(p,(size_t)(out->owned+hdr_len-p),"\r\n",2); if(!e) break; size_t ll=(size_t)(e-p); if(ll==0) break; if(ll>15 && starts_with_ci(p,ll,"content-length:",15)){ const char* v=p+15; const char* ve=e; trim_ws(&v,&ve); content_len=(size_t)std::strtoull(v,nullptr,10);} p=e+2; }
        size_t need=hdr_len+content_len; if(need>cap){ release(out); if(err&&err_cap) std::snprintf(err,err_cap,"too large"); return 413; }
        while(len<need){ int m=::recv(s,out->owned+len,(int)(need-len),0); if(m<=0) break; len+=(size_t)m; }
        if(len<need){ release(out); return 0; }
        const char* eol=find_sub(out->owned,len,"\r\n",2); if(!eol){ release(out); return 400; }
        if(starts_with_ci(out->owned,(size_t)(eol-out->owned),"GET ",4)) out->method=Method::Get;
        else if(starts_with_ci(out->owned,(size_t)(eol-out->owned),"POST ",5)) out->method=Method::Post;
        else if(starts_with_ci(out->owned,(size_t)(eol-out->owned),"OPTIONS ",8)) out->method=Method::Options;
        else out->method=Method::Other;
        const char* sp1=(const char*)std::memchr(out->owned,' ',(size_t)(eol-out->owned)); const char* sp2=sp1?(const char*)std::memchr(sp1+1,' ',(size_t)(eol-(sp1+1))):nullptr;
        if(sp1&&sp2){ size_t plen=(size_t)(sp2-(sp1+1)); if(plen>=kMaxPathBytes) plen=kMaxPathBytes-1; std::memcpy(out->path,sp1+1,plen); out->path[plen]=0; }
        p=eol+2; while(p+2 < out->owned+hdr_len){ const char* e=find_sub(p,(size_t)(out->owned+hdr_len-p),"\r\n",2); if(!e) break; size_t ll=(size_t)(e-p); if(ll==0) break; if(ll>14 && starts_with_ci(p,ll,"authorization:",14)){ const char* v=p+14; const char* ve=e; trim_ws(&v,&ve); size_t al=(size_t)(ve-v); if(al>=kMaxTokenBytes) al=kMaxTokenBytes-1; std::memcpy(out->auth,v,al); out->auth[al]=0;} p=e+2; }
        out->body=out->owned+hdr_len; out->body_len=content_len; out->owned[len]=0; return 200;
    }
    release(out); return 0;
}
void Server::release(Request* req) noexcept { if(req && req->owned){ std::free(req->owned); req->owned=nullptr; req->body=nullptr; req->body_len=0; } }
bool Server::send_error(int fd, int status, const char* code, const char* message, bool head_only) noexcept {
    json::Writer w; w.raw("{\"error\":{\"message\":"); json::write_quoted(w,message?message:"",std::strlen(message?message:"")); w.raw(",\"type\":"); json::write_quoted(w,code?code:"error",std::strlen(code?code:"error")); w.raw(",\"code\":"); json::write_quoted(w,code?code:"error",std::strlen(code?code:"error")); w.raw("}}");
    char hdr[256]; int n=std::snprintf(hdr,sizeof(hdr),"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", status,status_text(status),w.size());
    if(!raw_send((SOCKET)fd,hdr,(size_t)n)) return false;
    if(head_only) return true;
    return raw_send((SOCKET)fd,w.data(),w.size());
}
Response::~Response() noexcept {}
bool Response::send_all(const char* data, size_t len) noexcept { return raw_send((SOCKET)fd_, data, len); }
bool Response::send_json(int fd, int status, const char* body, size_t len) noexcept { fd_=fd; char hdr[256]; int n=std::snprintf(hdr,sizeof(hdr),"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", status,status_text(status),len); if(!send_all(hdr,(size_t)n)) return false; return send_all(body,len); }
bool Response::begin_stream(int fd, const char* content_type) noexcept { fd_=fd; streaming_=true; char hdr[256]; int n=std::snprintf(hdr,sizeof(hdr),"HTTP/1.1 200 OK\r\nContent-Type: %s\r\nTransfer-Encoding: chunked\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n", content_type?content_type:"text/event-stream"); return send_all(hdr,(size_t)n); }
bool Response::write_chunk(const char* data, size_t len) noexcept { char hdr[32]; int n=std::snprintf(hdr,sizeof(hdr),"%zx\r\n",len); if(!send_all(hdr,(size_t)n)) return false; if(!send_all(data,len)) return false; return send_all("\r\n",2); }
bool Response::end_chunked() noexcept { streaming_=false; return send_all("0\r\n\r\n",5); }

} // namespace moksha::http

#endif




