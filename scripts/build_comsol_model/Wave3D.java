import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.*;

/** Linear water-wave initial-value problem on the flat residual pool.
 * Velocity potential psi=Phi/(1 m^2/s). The top BC contains surface inertia.
 */
public class Wave3D {
  static Model solve() throws Exception {
    Properties cfg=new Properties();
    FileInputStream input=new FileInputStream("__CONTROL__");
    try {cfg.load(input);} finally {input.close();}
    File root=new File("__ROOT__");
    String cas=cfg.getProperty("case");
    Model m=ModelUtil.create("Wave");
    m.label("Flat residual pool | forced linear gravity waves");
    m.param().set("rad",cfg.getProperty("radius")+"[mm]");
    m.param().set("resvol",cfg.getProperty("volume")+"*1e-6[m^3]");
    m.param().set("H","resvol/(pi*rad^2)");
    m.param().set("hmesh",cfg.getProperty("hmesh")+"[mm]");
    m.param().set("Tforce","0.5[s]"); m.param().set("omegaF","2*pi/Tforce");
    m.param().set("grav","9.80665[m/s^2]"); m.param().set("acc","grav*tan(1[deg])");
    m.param().set("pscale","1[m^2/s]");
    double requested=Double.parseDouble(cfg.getProperty("volume"))*1e-6;
    if(Math.abs(m.param().evaluate("resvol")/requested-1.0)>1e-10)
      throw new IllegalArgumentException("Residual volume must evaluate in cubic metres");
    m.component().create("c",true); m.component("c").geom().create("g",3);
    m.component("c").geom("g").create("pool","Cylinder");
    m.component("c").geom("g").feature("pool").set("r","rad");
    m.component("c").geom("g").feature("pool").set("h","H");
    m.component("c").geom("g").run();
    m.component("c").selection().create("surf","Box");
    m.component("c").selection("surf").set("entitydim",2);
    m.component("c").selection("surf").set("condition","inside");
    m.component("c").selection("surf").set("zmin","H-1e-7[m]");
    m.component("c").variable().create("wave");
    m.component("c").variable("wave").set("gx","if(t<Tforce,acc*sin(omegaF*t),0[m/s^2])");
    m.component("c").variable("wave").set("gx_rate","if(t<Tforce,acc*omegaF*cos(omegaF*t),0[m/s^3])");
    m.component("c").variable("wave").set("eta","(x*gx-pscale*psit)/grav");
    m.component("c").variable("wave").set("rwave","sqrt(x^2+y^2)");
    m.component("c").variable("wave").set("lmode","besselj(1,1.841183781*rwave/rad)*x/max(rwave,1e-12[m])");
    m.component("c").physics().create("w","WeakFormPDE","g");
    m.component("c").physics("w").field("dimensionless").component(new String[]{"psi"});
    m.component("c").physics("w").prop("ShapeProperty").set("order",2);
    m.component("c").physics("w").create("free","WeakContribution",2);
    m.component("c").physics("w").feature("free").selection().named("surf");
    m.component("c").physics("w").feature("wfeq1").set("weak","-(psix*test(psix)+psiy*test(psiy)+psiz*test(psiz))");
    m.component("c").physics("w").feature("free").set("weakExpression","-(psitt-x*gx_rate/pscale)*test(psi)/grav");
    m.component("c").physics("w").feature("init1").set("psi","0");
    m.component("c").cpl().create("surfaceInt","Integration");
    m.component("c").cpl("surfaceInt").selection().named("surf");
    m.component("c").cpl().create("volumeInt","Integration");
    m.component("c").cpl("volumeInt").selection().all();
    m.component("c").mesh().create("mesh");
    m.component("c").mesh("mesh").create("tet","FreeTet");
    m.component("c").mesh("mesh").feature("size").set("custom",true);
    m.component("c").mesh("mesh").feature("size").set("hmax","hmesh");
    m.component("c").mesh("mesh").feature("size").set("hmin","0.45*hmesh");
    m.component("c").mesh("mesh").run();
    m.study().create("s"); m.study("s").create("time","Transient");
    m.study("s").feature("time").set("tlist","range(0,0.01,1.5)");
    m.study("s").feature("time").set("rtol","1e-6");
    m.study("s").createAutoSequences("sol");
    SolverFeature time=m.sol("sol1").feature("t1");
    time.set("tstepsbdf","manual");time.set("timestepbdf",cfg.getProperty("dt"));time.set("maxorder","2");
    m.sol("sol1").runAll();
    m.result().create("pg","PlotGroup3D");
    m.result("pg").label("Linear free-surface displacement");
    m.result("pg").create("surface","Surface");m.result("pg").feature("surface").set("expr","eta");
    m.result("pg").feature("surface").set("unit","mm");
    m.result("pg").feature("surface").create("sel","Selection");
    m.result("pg").feature("surface").feature("sel").selection().named("surf");
    m.result("pg").feature("surface").create("def","Deform");
    m.result("pg").feature("surface").feature("def").set("expr",new String[]{"0","0","eta"});
    m.result("pg").feature("surface").feature("def").set("scaleactive",true);
    m.result("pg").feature("surface").feature("def").set("scale","1");
    m.save(new File(root,"models/3D/wave3d_"+cas+".mph").getAbsolutePath());
    m.result().numerical().create("stat","EvalGlobal");
    String I="c.surfaceInt", J="c.volumeInt";
    String[] expr={"t",J+"(1)/(1e-6[m^3])",I+"(eta)/(1e-6[m^3])",I+"(lmode*eta)/"+I+"(lmode^2)/1[mm]",
        "rad*"+I+"(x*eta)/"+I+"(x^2)/1[mm]","0.5*grav*"+I+"(eta^2)+0.5*pscale^2*"+J+"(psix^2+psiy^2+psiz^2)"};
    m.result().numerical("stat").set("expr",expr);
    double[][] a=m.result().numerical("stat").getReal();
    PrintWriter w=new PrintWriter(new File(root,"results/raw_data/wave3d_"+cas+".csv"),"UTF-8");
    try {
      w.println("time_s,liquid_ml,net_displacement_ml,first_mode_mm,equivalent_rim_mm,energy_per_density_m5_s2");
      for (int j=0;j<a[0].length;j++){for(int i=0;i<a.length;i++){if(i>0)w.print(",");w.print(a[i][j]);}w.println();}
    } finally {w.close();}
    if(cas.equals("fine")){
      int rings=9, count=1+3*rings*(rings+1); double[][] coord=new double[3][count];
      double radius=Double.parseDouble(cfg.getProperty("radius"))*.001;
      double depth=Double.parseDouble(cfg.getProperty("volume"))*1.e-6/(Math.PI*radius*radius);
      int id=1;coord[2][0]=depth;
      for (int j=1;j<=rings;j++) for(int k=0;k<6*j;k++,id++) {
        double theta=2*Math.PI*k/(6*j);
        coord[0][id]=.995*radius*j/rings*Math.cos(theta); coord[1][id]=.995*radius*j/rings*Math.sin(theta);
        coord[2][id]=depth;
      }
      m.result().numerical().create("sample","Interp");
      m.result().numerical("sample").set("expr",new String[]{"eta/1[mm]"});
      m.result().numerical("sample").setInterpolationCoordinates(coord);
      double[][][] out=m.result().numerical("sample").getData();
      PrintWriter f=new PrintWriter(new File(root,"results/raw_data/wave3d_surface.csv"),"UTF-8");
      try {f.println("time_s,node,x_mm,y_mm,eta_mm");
        for(int j=0;j<a[0].length;j++) for(int k=0;k<count;k++)
          f.println(a[0][j]+","+k+","+1000*coord[0][k]+","+1000*coord[1][k]+","+out[0][j][k]);
      } finally {f.close();}
    }
    return m;
  }
  public static Model run(){try{return solve();}catch(Exception e){throw new RuntimeException(e);}}
  public static void main(String[] args){run();}
}
