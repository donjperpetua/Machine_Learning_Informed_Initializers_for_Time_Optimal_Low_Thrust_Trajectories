using System;
using System.Globalization;
class Integrate {
    const double mu=.01215058560962404;
    static void F(double[] s,double[] f,double c,double thrust) {
        double x=s[0],y=s[1],z=s[2],a=x+mu,b=a-1,q=y*y+z*z;
        double r=a*a+q,h=b*b+q,A=(1-mu)/(r*Math.Sqrt(r)),B=mu/(h*Math.Sqrt(h));
        double C=A+B,D=A/r+B/h,E=a*A/r+b*B/h,G=a*a*A/r+b*b*B/h;
        double l=s[10],n=s[11],o=s[12],mass=s[6],norm=Math.Sqrt(l*l+n*n+o*o);
        double u=-thrust/(mass*norm);
        f[0]=s[3];f[1]=s[4];f[2]=s[5];
        f[3]=2*s[4]+x-a*A-b*B+l*u;f[4]=(1-C)*y-2*s[3]+n*u;f[5]=-C*z+o*u;
        f[6]=-thrust/c;
        f[7]=l*(C-3*G-1)-3*E*(y*n+z*o);
        f[8]=-3*y*l*E+n*(C-3*y*y*D-1)-3*y*z*o*D;
        f[9]=-3*z*l*E-3*y*z*n*D+o*(C-3*z*z*D);
        f[10]=2*n-s[7];f[11]=-2*l-s[8];f[12]=-s[9];f[13]=-thrust*norm/(mass*mass);
    }
    // Dormand-Prince 5(4), adaptive scaled RMS error.
    static readonly double[][] coeff={
        new double[]{},new[]{1.0/5},new[]{3.0/40,9.0/40},new[]{44.0/45,-56.0/15,32.0/9},
        new[]{19372.0/6561,-25360.0/2187,64448.0/6561,-212.0/729},
        new[]{9017.0/3168,-355.0/33,46732.0/5247,49.0/176,-5103.0/18656},
        new[]{35.0/384,0,500.0/1113,125.0/192,-2187.0/6784,11.0/84}};
    static readonly double[] error={35.0/384-5179.0/57600,0,500.0/1113-7571.0/16695,125.0/192-393.0/640,-2187.0/6784+92097.0/339200,11.0/84-187.0/2100,-1.0/40};
    static double[] End(double[] v) {
        double tf=v[14],c=v[15],th=v[16],t=0,h=.015;
        if(tf<=0 || tf*th>=c || tf>30)throw new Exception();
        double[] s=new double[14],tmp=new double[14],err=new double[14];
        Array.Copy(v,s,14);
        double[][] k=new double[7][];
        for(int i=0;i<7;i++) k[i]=new double[14];
        for(int step=0;t<tf;step++){
            if(step>4000 || h<1e-13)throw new Exception();
            h=Math.Min(h,tf-t);
            for(int j=0;j<7;j++){
                Array.Copy(s,tmp,14);
                for(int a=0;a<j;a++){double weight=h*coeff[j][a];if(weight==0)continue;
                    for(int i=0;i<14;i++)tmp[i]+=weight*k[a][i];}
                F(tmp,k[j],c,th);
            }
            double e=0;
            for(int i=0;i<14;i++){
                double z=0;for(int j=0;j<7;j++)z+=error[j]*k[j][i];
                z*=h/(2e-12+2e-10*Math.Max(Math.Abs(tmp[i]),Math.Abs(s[i])));e+=z*z;
            }
            e=Math.Sqrt(e/14);
            if(double.IsNaN(e))throw new Exception();
            if(e<=1){Array.Copy(tmp,s,14);t+=h;}
            h*=Math.Max(.2,Math.Min(5,.9*Math.Pow(Math.Max(e,1e-14),-.2)));
        }return s;
    }
    static void Main(){
        System.Threading.Thread.CurrentThread.CurrentCulture=CultureInfo.InvariantCulture;
        string line;while((line=Console.ReadLine())!=null){
            try{double[] v=Array.ConvertAll(line.Split(' '),double.Parse);
                Console.WriteLine(string.Join(" ",Array.ConvertAll(End(v),x=>x.ToString("R"))));}
            catch{Console.WriteLine("failed");}
        }
    }
}

