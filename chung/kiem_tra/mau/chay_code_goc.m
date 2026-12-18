warning("off","all");
pkg load image
addpath(getenv('TOOLKIT'));
for k=1:6
 A=imread(sprintf('%d_A.png',k)); B=imread(sprintf('%d_B.png',k)); F=imread(sprintf('%d_F.png',k));
 A=A(101:220,201:360);B=B(101:220,201:360);F=F(101:220,201:360);
 a=double(A);b=double(B);f=double(F);
 printf('%d EN %.8f MI %.8f SF %.8f SD %.8f VIF %.8f SCD %.8f Qabf %.8f Nabf %.8f\n',k,entropy(F),MI_evaluation(A,B,F,256),SF_evaluation(f),SD_evaluation(f),vifp_mscale(a,f)+vifp_mscale(b,f),analysis_SCD(a,b,f),analysis_Qabf(a,b,f),analysis_nabf(f,a,b)); fflush(stdout);
end
