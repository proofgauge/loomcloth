// CPU orthographic rasterizer. No geometry changes after collision checks.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
using namespace std;
struct V {
    float x,y,z;
    V operator*(float b) const{return {x*b,y*b,z*b};}
    V operator*(V b) const{return {x*b.x,y*b.y,z*b.z};}
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    V unit()const{return *this*(1.f/sqrtf(max(1e-20f,dot(*this))));}
};
float sat(float x){return clamp(x,0.f,1.f);}
float ease(float x){x=sat(x);return x*x*(3-2*x);}
float lerp(float a,float b,float t){return a+(b-a)*t;}
float grain(int x,int y){
    uint32_t s=uint32_t(x)*1588635695u+uint32_t(y)*1117695901u;
    s^=s>>15;s*=0x68e31da4u;s^=s>>13;
    return float(s>>8)/16777216.f;
}
float noise(float x,float y){
    int i=floorf(x),j=floorf(y);
    return lerp(lerp(grain(i,j),grain(i+1,j),ease(x-i)),
                lerp(grain(i,j+1),grain(i+1,j+1),ease(x-i)),ease(y-j))-.5f;
}
struct Fiber {
    V dye;
    float sheen;
};
// UV is in material metres. Use alternating weft and warp with slubs,
// filtering the individual picks according to projected yarn width.
Fiber yarn(float u,float v,float footprint,V dye,int id,float border){
    float U=2.72f*u,W=2.72f*v;
    float mottled=noise(U,W)+.47f*noise(3.6f*U,3.6f*W)+.21f*noise(10.7f*U,10.7f*W);
    if(id>=10){
        float mm[]={.00078f,.00104f,.00053f,.00208f,.00149f,.00110f};
        float pitch=mm[id-10];
        float x=u/pitch,y=v/pitch;
        float nap=noise(x*.51f,y*.53f);
        float slub=noise(x*.283f,v*5.2f)+noise(y*.291f,u*4.1f);
        float variation=.102f*mottled+(.12f*slub+.116f*nap)*ease((.0085f-footprint)/.0077f);
        float detail=ease(1.75f-footprint/pitch*1.93f);
        if(detail>0){
            float a=x+.113f*noise(y*.079f,x*.32f),b=y+.13f*noise(x*.091f,y*.24f);
            float warp=cosf(6.283185f*a),weft=cosf(6.283185f*b);
            float alt=sinf(3.141593f*a)*sinf(3.141593f*b);
            float lay=.5f+.5f*alt;
            float up=lerp(warp,weft,lay);
            float deep=1-sat(1.25f-.62f*warp-.62f*weft);
            variation+=detail*(-.283f*up-.36f*deep+.162f*noise(a*6,b*5)+.12f*alt);
        }
        // Welt and two rows of small stitches along both selvages.
        if(border<.018f){
            float seam=fabsf(border-.0108f);
            float t=ease((.0032f-footprint)/.0027f);
            float along=.5f+.5f*cosf(1047.2f*(u+v-border));
            variation+=t*(.23f*ease(1-seam/.00135f)*along-.25f*ease(1-fabsf(seam-.0016f)/.00084f));
        }
        float luster=id==12?.485f:(id==13?.21f:.31f);
        return {dye*(1+variation),luster};
    }
    if(id==2){
        float a=u+.067f*noise(7*u,v)+.016f*noise(16*u,v*4);
        float rings=.086f*cosf(a*262)+.09f*cosf(711*a);
        return {dye*(1+.24f*mottled+.34f*noise(a*48,v*3)+rings*ease(1-footprint*173)),.092f};
    }
    if(id==3)return {dye*(.94f+.126f*cosf(1166*u+632*v)*ease(1-footprint*199)),.135f};
    if(id==4)return {dye*(.813f+.11f*mottled),.21f};
    if(id==5)return {dye*1.36f,.36f};
    return {dye*(1+.041f*mottled),.086f};
}
struct Pixel {V normal,albedo;float sheen;};
struct View {
    int w,h;
    float scale;
    float pixel=1.f;
    vector<float> depth;
    vector<Pixel> pixels;
    View(int w,int h,float size,bool shadow):w(w),h(h),scale(h/size),depth(w*h,-1e5f),pixels(shadow?0:w*h){}
    V project(V v)const{return {w*.5f+scale*v.x,h*.5f-scale*v.y,v.z};}
    void tri(V* p,V* norm,V* color,V* attr,int* f,int id){
        V a=project(p[f[0]]),b=project(p[f[1]]),c=project(p[f[2]]);
        int x0=max(0,int(ceilf(min({a.x,b.x,c.x})))),x1=min(w-1,int(max({a.x,b.x,c.x})));
        int y0=max(0,int(ceilf(min({a.y,b.y,c.y})))),y1=min(h-1,int(max({a.y,b.y,c.y})));
        if(x1<x0||y1<y0)return;
        V e=b-a,g=c-a;
        float den=e.x*g.y-e.y*g.x;
        if(fabsf(den)<1e-8f)return;
        float pitch=0;
        if(attr){
            V d=attr[1]-attr[0],l=attr[2]-attr[0];
            pitch=pixel*sqrtf(fabsf((d.x*l.y-d.y*l.x)/den));
        }
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            float i=((x-a.x)*g.y-(y-a.y)*g.x)/den,j=(e.x*(y-a.y)-e.y*(x-a.x))/den;
            if(i<-.000001f||j<-.000001f||i+j>1.000001f)continue;
            int idx=y*w+x;
            float z=a.z+e.z*i+g.z*j;
            if(z<=depth[idx])continue;
            depth[idx]=z;
            if(!attr)continue;
            auto read=[&](V* v){return v[f[0]]*(1-i-j)+v[f[1]]*i+v[f[2]]*j;};
            V n=read(norm).unit();
            if(n.z<0)n=n*(-1);
            V uv=attr[0]*(1-i-j)+attr[1]*i+attr[2]*j;
            auto wool=yarn(uv.x,uv.y,pitch,read(color),id,uv.z);
            pixels[idx]={n,wool.dye,wool.sheen};
        }
    }
};
struct Light {
    V l,h,v;
    View d;
    Light(V axis,int size,float span=3.35f):l(axis.unit()),h(V{0,1,0}.cross(l).unit()),v(l.cross(h)),d(size,size,span,true){}
    V map(V p)const{return {h.dot(p),v.dot(p),l.dot(p)};}
    float shade(V p,V n,V* disk,int count,float softness)const{
        V q=d.project(map(p));
        float bias=.0017f+.0018f*(1-sat(n.dot(l)));
        float pen=0,hit=0;
        for(int i=0;i<10;i++){
            int x=roundf(q.x+disk[i].x*13),y=roundf(q.y+disk[i].y*13);
            if(x<0||x>=d.w||y<0||y>=d.h)continue;
            float off=d.depth[y*d.w+x]-q.z;
            if(off>bias){pen+=off;hit++;}
        }
        float penumbra=1.15f+min(.078f,softness*pen/max(1.f,hit))*d.scale;
        float shadow=0;
        for(int i=0;i<count;i++){
            float dx=disk[i].x*penumbra,dy=disk[i].y*penumbra;
            int x=roundf(q.x+dx),y=roundf(q.y+dy);
            if(x<0||x>=d.w||y<0||y>=d.h)continue;
            float dep=d.depth[y*d.w+x]-q.z;
            shadow+=sat((dep-bias-.38f*disk[i].z*penumbra/d.scale)*480);
        }
        return 1.f-shadow/count;
    }
};
extern "C" void render(int w,int h,float size,float mid,float tilt,int quality,int nv,V* pts,V* color,
                        int nf,int* faces,V* attr,int* mat,unsigned char *out,int mode,float yaw){
    // Four subpixel samples for stills keep the fine selvages legible.
    // Retain the final pixel footprint for the yarn filter.
    if(quality){w*=2;h*=2;}
    View base(w,h,size,false);
    if(quality)base.pixel=2.f;
    float reach=max(1.02f,size*float(w)/h+.32f);
    Light key({-.83f,mode==1?.91f:.81f,.47f},quality==1?2048:1152,reach),rim({.80f,.63f,-.62f},1024,reach);
    vector<V> normals(nv),a(nv),b(nv);
    for(int i=0;i<nv;i++){a[i]=key.map(pts[i]);b[i]=rim.map(pts[i]);}
    for(int j=0;j<nf;j++){
        int *f=faces+3*j;
        V x=pts[f[0]],y=pts[f[1]],z=pts[f[2]],n=(y-x).cross(z-x).unit();
        for(int k=0;k<3;k++)normals[f[k]]=normals[f[k]]+n;
        key.d.tri(a.data(),nullptr,nullptr,nullptr,f,0);
        rim.d.tri(b.data(),nullptr,nullptr,nullptr,f,0);
    }
    for(auto& n:normals)n=n.unit();
    for(int j=0;j<nf;j++)base.tri(pts,normals.data(),color,attr+j*3,faces+j*3,mat[j]);
    V disk[128],ao[128];
    int ns=quality==2?8:(quality?32:12);
    for(int i=0;i<ns;i++){
        float k=(i+.5f)/ns,t=i*2.39996323f;
        disk[i]=V{cosf(t),sinf(t),1}*sqrtf(k);
        ao[i]=V{cosf(t),sinf(t),1}*(.004f+k*k*.118f);
    }
    float ct=cosf(tilt),st=sinf(tilt);
    V half=(key.l+V{0,0,1}).unit(),fill=V{.78f,.23f,.8f}.unit();
    vector<V> row(quality?w/2:0);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int idx=y*w+x;
        float px=(x-w*.5f)/base.scale,py=(h*.5f-y)/base.scale,z=base.depth[idx];
        V light;

        if(z<-99){
            float groundZ=(-mid-py*ct)/max(.0001f,st);
            float k=sat(.084f+.78f*y/h-.13f*px*px/(size*size));
            light=V{.045f,.052f,.063f}+V{.251f,.214f,.163f}*k;
            if(mode!=0){
                float air=ease(.44f+py/size);
                light=V{.77f,.726f,.583f}*(1-air)+V{.152f,.269f,.373f}*air;
                light=light+V{1,1,1}*(noise(px*.37f,py*3.11f)*.089f);
            }
            if(st>.01f&&groundZ<.69f*size&&groundZ>-size*3.2f&&mode!=2){
                V pos{px,py,groundZ};
                float weight=ease(1+groundZ/(size*3.2f));
                float X=px*cosf(yaw)+(groundZ*ct-py*st)*sinf(yaw),Z=(groundZ*ct-py*st)*cosf(yaw)-px*sinf(yaw);
                float rock=noise(1.31f*X,1.31f*Z)+.45f*noise(13*X,13*Z)+.313f*noise(76*X,76*Z);
                float sun=key.shade(pos,{0,ct,st},disk,ns,.177f);
                float lum=(.48f+.52f*sun)*(1+.215f*rock)*(1-.04f*px*px/(size*size));
                V ground=mode==1?V{.498f,.371f,.235f}:V{.207f,.171f,.138f};
                light=light*(1-weight)+ground*lum*weight;
            }
        }else{
            V p{px,py,z};
            Pixel pix=base.pixels[idx];
            V n=pix.normal;
            float occ=0;
            for(int j=0;j<ns;j++){
                V q=ao[j];
                int u=roundf(x+q.x*base.scale),v=roundf(y+q.y*base.scale);
                if(u<0||u>=w||v<0||v>=h)continue;
                V r={(u-x)/base.scale,(y-v)/base.scale,base.depth[v*w+u]-z};
                float len=sqrtf(r.dot(r));
                occ+=sat((r.dot(n)-.00065f)/max(.0001f,len)-.075f)*sat(1-len*5.5f);
            }
            float ambient=expf(-4.6f*occ/ns);
            float main=key.shade(p,n,disk,ns,.125f);
            float back=rim.shade(p,n,disk,ns/2,.09f);
            float front=sat(.04f+.96f*n.dot(key.l))*main;
            float edge=sat(n.dot(rim.l))*back;
            V diffuse=V{.20f,.205f,.224f}*(.93f+.45f*n.y)+V{.19f,.208f,.248f}*sat(n.dot(fill));
            diffuse=diffuse+V{1.58f,1.31f,1.05f}*front+V{1.14f,.91f,.66f}*edge;
            float spec=powf(sat(n.dot(half)),pix.sheen>.4f?40:13)*main;
            float fuzz=powf(1-n.z,3)*pix.sheen;
            V reflection=V{1.f,.865f,.716f}*(fuzz*(.12f+.57f*edge+.19f*front)+spec*(pix.sheen>.4f?.169f:.018f));
            light=(diffuse*pix.albedo+reflection)*ambient;
            if(mode==1){
                float aerial=ease((-z-1.1f)*.23f);
                light=light*V{1.044f,1.012f,1.f}*V{1.f,.997f,.949f}*(1-.48f*aerial)+V{.71f,.677f,.578f}*(.48f*aerial);
            }

        }
        if(quality){
            auto& value=row[x/2];
            if(!(x%2)&&!(y%2))value={0,0,0};
            value=value+light;
            if(!(x%2)||!(y%2))continue;
            idx=(y/2)*(w/2)+(x/2);
            light=value*.25f;
        }
        auto byte=[](float c){float l=c<.73f?c:1-.27f*expf((.73f-c)/.27f);return uint8_t(255*powf(sat(l),.455f)+.5f);};
        out[idx*3]=byte(light.x);out[idx*3+1]=byte(light.y);out[idx*3+2]=byte(light.z);
    }
}
