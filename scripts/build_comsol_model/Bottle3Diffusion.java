import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.*;

/** COMSOL 5.4. Liquid-only 3D molecular relaxation following a stratified refill.
 * Mesh coordinates are metres. No flux through the wall or stationary free surface.
 */
public class Bottle3Diffusion {
  private static Model solve() throws Exception {
    File root = new File("__PROJECT_DIR__");
    BufferedReader controller = new BufferedReader(new FileReader("__KIND_FILE__"));
    String kind;
    try {kind=controller.readLine();} finally {controller.close();}
    File dir = new File(root, "models/3D");
    Properties props = new Properties();
    FileInputStream in = new FileInputStream(new File(dir,kind+"_physics.properties"));
    try {props.load(in);} finally {in.close();}
    Model m = ModelUtil.create("Bottle3");
    m.label(kind + " | liquid diffusion after a stratified refill");
    m.modelPath(dir.getAbsolutePath());
    m.param().set("Dwater", props.getProperty("D")+"[m^2/s]");
    m.param().set("hres", props.getProperty("hres")+"[m]");
    m.param().set("wtrans", props.getProperty("width")+"[m]");
    m.param().set("Trest", props.getProperty("interval")+"[s]");
    m.component().create("comp1", true);
    m.component("comp1").geom().create("geom1",3);
    m.component("comp1").mesh().create("mesh1");
    m.component("comp1").mesh("mesh1").create("imp1","Import");
    m.component("comp1").mesh("mesh1").feature("imp1").set("filename",new File(dir,kind+"_liquid.mphtxt").getAbsolutePath());
    m.component("comp1").mesh("mesh1").run();
    m.component("comp1").physics().create("tds","CoefficientFormPDE","geom1");
    m.component("comp1").physics("tds").label("Old-water fraction (diffusion, zero normal flux)");
    m.component("comp1").physics("tds").field("dimensionless").component(new String[]{"c"});
    m.component("comp1").physics("tds").prop("ShapeProperty").set("order",1);
    m.component("comp1").physics("tds").feature("cfeq1").set("c","Dwater");
    m.component("comp1").physics("tds").feature("cfeq1").set("a","0");
    m.component("comp1").physics("tds").feature("cfeq1").set("f","0");
    m.component("comp1").physics("tds").feature("cfeq1").set("da","1");
    m.component("comp1").physics("tds").feature("init1").set("c","0.5*(1-tanh((z-hres)/wtrans))");
    m.study().create("std1");
    m.study("std1").create("time","Transient");
    m.study("std1").feature("time").set("tlist","Trest*range(0,0.05,1)");
    m.study("std1").feature("time").set("rtol",1e-6);
    m.component("comp1").cpl().create("intliq","Integration");
    m.component("comp1").cpl("intliq").selection().all();
    m.component("comp1").cpl().create("minliq","Minimum");
    m.component("comp1").cpl("minliq").selection().all();
    m.component("comp1").cpl().create("maxliq","Maximum");
    m.component("comp1").cpl("maxliq").selection().all();
    m.study("std1").run();
    m.result().numerical().create("audit","EvalGlobal");
    String[] expressions={"t","1e6*comp1.intliq(1)","1e6*comp1.intliq(c)","1e6*comp1.intliq(c*(z<hres))","comp1.minliq(c)","comp1.maxliq(c)"};
    m.result().numerical("audit").set("expr",expressions);
    double[][] v=m.result().numerical("audit").getReal();
    PrintWriter out=new PrintWriter(new File(root,"results/raw_data/geo3_"+kind+"_comsol.csv"),"UTF-8");
    try {
      out.println("time_s,liquid_ml,old_ml,old_in_upright_residual_ml,cmin,cmax");
      for (int k=0;k<v[0].length;k++) {
        for (int i=0;i<v.length;i++) {if (i>0) out.print(","); out.print(v[i][k]);}
        out.println();
      }
    } finally {out.close();}
    m.result().create("pg3d","PlotGroup3D");
    m.result("pg3d").label("Old-water fraction in bottom and body");
    m.result("pg3d").create("slc1","Slice");
    m.result("pg3d").feature("slc1").set("expr","c");
    m.result("pg3d").feature("slc1").set("quickplane","zx");
    m.result("pg3d").feature("slc1").set("quickynumber",1);
    m.save(new File(dir,kind+"_diffusion.mph").getAbsolutePath());
    System.out.println("BOTTLE3_COMPLETED "+kind);
    return m;
  }
  public static Model run() {try {return solve();} catch(Exception e){throw new RuntimeException(e);}}
  public static void main(String[] args) {run();}
}
