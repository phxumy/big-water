import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.*;

/** Three-dimensional, rocking-gravity, water/air CFD on the residual pool of a flat bottle.
 * The companion Python launcher substitutes numeric inputs into a private build copy. */
public class ResidualSlosh {
  static final String OUT = "__OUTPUT_DIR__";
  static final String RADIUS = "__RADIUS__", VOLUME = "__VOLUME__", RHO = "__RHO__", MU = "__MU__";
  static final String HMAX = "__HMAX__", TILT = "__ANGLE__", DT = "__DT__";
  static final String GAMMA = "__GAMMA__", END = "__END__";
  static final boolean CONSERVATIVE = __CONSERVATIVE__;
  static final String[] NAMES = {"time_s","water_ml","centroid_x_mm","centroid_z_mm","liquid_rms_speed_m_s","alpha_min","alpha_max"};
  public static Model run() throws Exception {
    Model m = ModelUtil.create("Slosh");
    m.label("Residual pool under oscillating gravity");
    m.param().set("rad",RADIUS+"[mm]");
    m.param().set("Vres",VOLUME+"[ml]");
    m.param().set("pool", "Vres/(pi*rad^2)");
    m.param().set("ceiling","pool+0.45*rad");
    m.param().set("hmesh",HMAX+"[mm]");
    m.param().set("epsLS","0.24*hmesh");
    m.param().set("rhoW",RHO+"[kg/m^3]");
    m.param().set("muW",MU+"[Pa*s]");
    m.param().set("theta0",TILT+"[deg]");
    m.param().set("period","__PERIOD__[s]");
    m.component().create("c",true);
    m.component("c").geom().create("g",3);
    m.component("c").geom("g").create("tank","Cylinder");
    m.component("c").geom("g").feature("tank").set("r","rad");
    m.component("c").geom("g").feature("tank").set("h","ceiling");
    m.component("c").geom("g").run();
    m.component("c").variable().create("vars");
    m.component("c").variable("vars").set("angle","theta0*sin(2*pi*t/period)");
    m.component("c").variable("vars").set("water","1-phils");
    m.component("c").variable("vars").set("water0","0.5*(1-tanh((z-pool)/(2*epsLS)))");
    m.param().set("dzLS","ceiling/ceil(ceiling/(0.33*hmesh))");
    m.component("c").variable("vars").set("zlo","dzLS*floor(z/dzLS)");
    m.component("c").variable("vars").set("fracZ","(z-zlo)/dzLS");
    m.component("c").variable("vars").set("a0mesh","0.5*(1-(1-fracZ)*tanh((zlo-pool)/(2*epsLS))-fracZ*tanh((zlo+dzLS-pool)/(2*epsLS)))");
    m.component("c").variable("vars").set("rho0","1.184[kg/m^3]+(rhoW-1.184[kg/m^3])*a0mesh");
    m.component("c").physics().create("spf","LaminarFlow","g");
    m.component("c").physics().create("ls","LevelSet","g");
    if(CONSERVATIVE){
      m.component("c").physics("ls").prop("AdvancedSettingProperty").set("ConvectiveTerm","ConservativeForm");
      m.component("c").physics("ls").prop("LevelSetStabilization").set("LevelSetCrosswindDiffusion",false);
    }
    // Equal velocity of the phases. Clip only material interpolation, audit raw phase integrals.
    m.component("c").variable("vars").set("aw","max(0,min(1,water))");
    m.component("c").physics("ls").feature("lsm1").set("u_src","userdef");
    m.component("c").physics("ls").feature("lsm1").set("u",new String[]{"u","v","w"});
    m.component("c").physics("spf").feature("fp1").set("rho_mat","userdef");
    m.component("c").physics("spf").feature("fp1").set("rho","aw*rhoW+(1-aw)*1.184[kg/m^3]");
    m.component("c").physics("spf").feature("fp1").set("mu_mat","userdef");
    m.component("c").physics("spf").feature("fp1").set("mu","aw*muW+(1-aw)*1.85e-5[Pa*s]");
    m.component("c").physics("spf").create("gravity","VolumeForce",3);
    m.component("c").physics("spf").feature("gravity").selection().all();
    // The pressure unknown excludes the initial vertical hydrostatic head.
    m.component("c").physics("spf").feature("gravity").set("F",new String[]{"spf.rho*g_const*sin(angle)","0","(rho0-spf.rho*cos(angle))*g_const"});
    m.component("c").physics("spf").create("pref","PressurePointConstraint",0);
    m.component("c").physics("spf").feature("pref").selection().set(new int[]{1});
    String[] options=m.component("c").physics("ls").feature("init1").getAllowedPropertyValues("InitialValuesOption");
    System.out.println("Initial level set options "+Arrays.toString(options));
    for (String v:options)
      if (!v.equals("SpecifyPhase")) {m.component("c").physics("ls").feature("init1").set("InitialValuesOption",v);break;}
    m.component("c").physics("ls").feature("init1").set("phils_init","0.5*(1+tanh((z-pool)/(2*epsLS)))");
    m.component("c").physics("ls").feature("lsm1").set("epsilon_ls","epsLS");
    m.component("c").physics("ls").feature("lsm1").set("gamma",GAMMA+"[m/s]");
    for (String[] op : new String[][]{{"iw","Integration"},{"low","Minimum"},{"high","Maximum"}}) {
      m.component("c").cpl().create(op[0],op[1]); m.component("c").cpl(op[0]).selection().all();
    }
    m.component("c").mesh().create("mesh");
    m.component("c").selection().create("floor","Box");
    m.component("c").selection("floor").set("entitydim",2);
    m.component("c").selection("floor").set("condition","inside");
    m.component("c").selection("floor").set("zmax","1e-6[m]");
    m.component("c").mesh("mesh").create("tri","FreeTri");
    m.component("c").mesh("mesh").feature("tri").selection().named("floor");
    m.component("c").mesh("mesh").create("sw","Sweep");
    m.component("c").mesh("mesh").feature("sw").create("dist","Distribution");
    m.component("c").mesh("mesh").feature("sw").feature("dist").set("numelem","ceil(ceiling/(0.33*hmesh))");
    m.component("c").mesh("mesh").feature("size").set("custom",true);
    m.component("c").mesh("mesh").feature("size").set("hmax","hmesh");
    m.component("c").mesh("mesh").feature("size").set("hmin","0.4*hmesh");
    m.component("c").mesh("mesh").run();
    m.study().create("study");
    m.study("study").create("time","Transient");
    m.study("study").feature("time").set("tlist","range(0,0.01,"+END+")");
    m.study("study").feature("time").set("rtol","0.001");
    m.study("study").createAutoSequences("sol");
    if(CONSERVATIVE){
      for(String[] sc:new String[][]{{"c_u","0.1"},{"c_p","100"},{"c_phils","1"}}){
        m.sol("sol1").feature("v1").feature(sc[0]).set("scalemethod","manual");
        m.sol("sol1").feature("v1").feature(sc[0]).set("scaleval",sc[1]);
      }
    }
    for(String tag:m.sol("sol1").feature().tags())
      if (m.sol("sol1").feature(tag).getType().equals("Time")) {
        SolverFeature time=m.sol("sol1").feature(tag);
        for(String sub:time.feature().tags())
          if(time.feature(sub).getType().equals("Segregated"))time.feature(sub).active(false);
        time.create("directW","Direct");
        time.create("coupledW","FullyCoupled");
        time.feature("coupledW").set("linsolver","directW");
        if(CONSERVATIVE){
          time.feature("coupledW").set("maxiter",16);
          time.feature("coupledW").set("jtech","onevery");
        }
        time.set("tstepsbdf","manual");
        time.set("timestepbdf",DT);
        time.set("maxorder","2");
      }
    m.sol("sol1").runAll();
    m.result().create("interface","PlotGroup3D");
    m.result("interface").label("Water-air interface under rocking effective gravity");
    m.result("interface").create("iso","Isosurface");
    m.result("interface").feature("iso").set("expr","phils");
    m.result("interface").feature("iso").set("levelmethod","levels");
    m.result("interface").feature("iso").set("levels","0.5");
    m.save(OUT+"/pool.mph");
    m.result().numerical().create("audit","EvalGlobal");
    String[] expr={"t","c.iw(c.water)/1[ml]","c.iw(x*c.water)/c.iw(c.water)/1[mm]",
        "c.iw(z*c.water)/c.iw(c.water)/1[mm]","sqrt(c.iw(c.water*c.spf.U^2)/c.iw(c.water))","c.low(c.water)","c.high(c.water)"};
    m.result().numerical("audit").set("expr",expr);
    double[][] data=m.result().numerical("audit").getReal();
    PrintWriter out=new PrintWriter(new File(OUT+"/history.csv"),"UTF-8");
    try {
      out.println(String.join(",",NAMES));
      for(int j=0;j<data[0].length;j++) {
        for(int i=0;i<data.length;i++){ if(i>0)out.print(",");out.printf(Locale.US,"%.14g",data[i][j]);}
        out.println();
      }
    } finally { out.close(); }
    return m;
  }
  public static void main(String[] args) throws Exception {run();}
}
