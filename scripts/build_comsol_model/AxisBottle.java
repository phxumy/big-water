import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.Properties;

/** COMSOL 5.4: axisymmetric, moving planar liquid surface. SI internally. */
public class AxisBottle {
    private static final double[] X = {0, .36, .56, .70, .84, 1};
    private static final double[] B = {1, .55, 0, .45, 0, .15};
    private static String scaled(double q, String scale) { return q+"*"+scale; }

    private static void box(Model m, String tag, int dim, String xmin, String xmax,
                            String ymin, String ymax) {
        m.component("water").selection().create(tag,"Box");
        SelectionFeature s=m.component("water").selection(tag);
        s.set("entitydim",dim); s.set("condition","inside");
        s.set("xmin",xmin); s.set("xmax",xmax); s.set("ymin",ymin); s.set("ymax",ymax);
        if (s.entities(dim).length==0) throw new IllegalArgumentException("Empty selection "+tag);
    }

    private static void polygon(Model m, String comp, String[] x, String[] y) {
        String id=comp.equals("water")?"geom1":"outline";
        m.component(comp).geom().create(id,2);
        GeomSequence g=m.component(comp).geom(id);
        g.axisymmetric(true);
        g.create("section","Polygon");
        g.feature("section").set("source","vectors");
        g.feature("section").set("x",x); g.feature("section").set("y",y);
        g.run();
    }

    private static void geometry(Model m, boolean useResidualReference) {
        double mean=0;
        String bottom="Bdepth*"+B[B.length-1];
        for(int i=X.length-2;i>=0;i--) {
            double x=X[i], y=X[i+1], b=B[i], c=B[i+1];
            mean+=(y-x)*(x*(b+c)+(y-x)*(b+2*c)/3);
            String line="Bdepth*("+b+"+("+c+"-"+b+")*(s/Rbody-"+x+")/"+(y-x)+")";
            bottom="if(s/Rbody<"+y+","+line+","+bottom+")";
        }
        m.param().set("bmean",scaled(mean,"Bdepth"));
        m.param().set("H0","Vstart/(pi*Rbody^2)+bmean");
        m.param().set("Hfull","Vfull/(pi*Rbody^2)+bmean");
        m.param().set("Href",useResidualReference?"sqrt(Hfull*(Vres/(pi*Rbody^2)+bmean))":"sqrt(Hfull*H0)");
        if(m.param().evaluate("H0")<=m.param().evaluate("Bdepth") ||
           m.param().evaluate("Hfull")>m.param().evaluate(".90*Hbody"))
            throw new IllegalArgumentException("Wet surface must lie above the entire floor and below the shoulder.");
        m.func().create("floor","Analytic");
        m.func("floor").set("funcname","floorZ"); m.func("floor").set("args","s");
        m.func("floor").set("expr",bottom); m.func("floor").set("argunit","m"); m.func("floor").set("fununit","m");
        String[] x=new String[X.length+4],y=new String[x.length];
        for(int i=0;i<X.length;i++){x[i]=scaled(X[i],"Rbody");y[i]=scaled(B[i],"Bdepth");}
        x[X.length]="Rbody";x[X.length+1]="a";x[X.length+2]="0.30*a";x[X.length+3]="0";
        for(int i=X.length;i<x.length;i++)y[i]="Href";
        m.component().create("water",true); polygon(m,"water",x,y);
        String[] ox=new String[X.length+4],oy=new String[ox.length];
        System.arraycopy(x,0,ox,0,X.length);System.arraycopy(y,0,oy,0,X.length);
        ox[X.length]="Rbody";oy[X.length]=".90*Hbody";
        ox[X.length+1]="a";oy[X.length+1]=".97*Hbody";
        ox[X.length+2]="a";oy[X.length+2]="Hbody";
        ox[X.length+3]="0";oy[X.length+3]="Hbody";
        m.component().create("bottle",true); polygon(m,"bottle",ox,oy);
        m.component("bottle").label("Reference bottle outline, including dry shoulder and neck");
        box(m,"top",1,"-1e-7","Rbody+1e-7","Href-1e-7","Href+1e-7");
        box(m,"port",1,"-1e-7","a+1e-7","Href-1e-7","Href+1e-7");
        box(m,"jetface",1,".30*a-1e-7","a+1e-7","Href-1e-7","Href+1e-7");
        box(m,"core",1,"-1e-7",".30*a+1e-7","Href-1e-7","Href+1e-7");
        box(m,"annulus",1,"a-1e-7","Rbody+1e-7","Href-1e-7","Href+1e-7");
    }

    private static void physics(Model m, boolean fill, boolean conservative, boolean stopAtEnd) {
        m.component("water").common().create("map","PrescribedDeformation");
        m.component("water").common("map").selection().all();
        m.component("water").common("map").set("prescribedDeformation",
            new String[]{"0","0","(H0-Href+dh)*(Z-floorZ(R))/(Href-floorZ(R))"});
        m.component("water").variable().create("vars");
        m.component("water").variable("vars").set("Qact","Qnom*(1-exp(-t/tramp))");
        m.component("water").variable("vars").set("dh","Qnom*(t-tramp*(1-exp(-t/tramp)))/(pi*Rbody^2)");
        if(stopAtEnd) {
            String start=".5*(1-cos(pi*t/tramp))", stop=".5*(1-cos(pi*(tpulse-t)/tramp))";
            m.component("water").variable("vars").set("Qact","Qnom*if(t<tramp,"+start+",if(t<tpulse-tramp,1,if(t<tpulse,"+stop+",0)))");
            String integrated="if(t<tramp,(t-tramp/pi*sin(pi*t/tramp))/2,if(t<tpulse-tramp,t-tramp/2,if(t<tpulse,tpulse-tramp-(tpulse-t-tramp/pi*sin(pi*(tpulse-t)/tramp))/2,tpulse-tramp)))";
            m.component("water").variable("vars").set("dh","Qnom*("+integrated+")/(pi*Rbody^2)");
        }
        m.component("water").variable("vars").set("hdot","Qact/(pi*Rbody^2)");
        m.component("water").variable("vars").set("jet","2*Qact/(pi*a^2)*(1-(r/a)^2)");
        m.component("water").variable("vars").set("pWater","p+rhoWater*9.80665[m/s^2]*(H0+dh-z)");
        m.component("water").cpl().create("iw","Integration"); m.component("water").cpl("iw").selection().all();
        m.component("water").cpl().create("itop","Integration"); m.component("water").cpl("itop").selection().geom("geom1",1);
        m.component("water").cpl("itop").selection().named("top");
        m.component("water").cpl().create("ijet","Integration"); m.component("water").cpl("ijet").selection().geom("geom1",1);
        m.component("water").cpl("ijet").selection().named("port");
        m.component("water").cpl().create("iring","Integration"); m.component("water").cpl("iring").selection().geom("geom1",1);
        m.component("water").cpl("iring").selection().named("annulus");
        Physics sp=m.component("water").physics().create("spf",fill?"TurbulentFlowkeps":"LaminarFlow","geom1");
        sp.feature("fp1").set("rho_mat","userdef"); sp.feature("fp1").set("rho","rhoWater");
        sp.feature("fp1").set("mu_mat","userdef"); sp.feature("fp1").set("mu","visc");
        PhysicsFeature inlet=sp.feature().create("exchange","Inlet",1);
        inlet.selection().named("jetface"); inlet.set("ComponentWise","VelocityFieldComponentWise");
        inlet.set("u0",new String[]{"0","0","hdot-jet"});
        if(fill) { inlet.set("IT","0.05"); inlet.set("LT","0.07*2*a"); }
        PhysicsFeature plane=sp.feature().create("planar","Inlet",1);
        plane.selection().named("annulus"); plane.set("ComponentWise","VelocityFieldComponentWise");
        plane.set("u0",new String[]{"0","0","hdot"});
        if(fill) {plane.set("IT","0.05");plane.set("LT","0.07*2*a");}
        // Pressure opening in the centre of the port supplies a gauge and the
        // flux adjustment required by the discrete divergence equation.
        sp.feature().create("atmos","Outlet",1).selection().named("core");
        Physics ds=m.component("water").physics().create("tds","DilutedSpecies","geom1");
        if(conservative) ds.prop("AdvancedSettings").set("ConvectiveTerm","cons");
        ds.feature("cdm1").set("u_src","root.water.u");
        ds.feature("cdm1").set("D_c",fill?"Dm+spf.muT/(rhoWater*Sct)":"Dm");
        ds.feature("init1").set("initc","1[mol/m^3]");
        if(fill) {
            PhysicsFeature f=ds.feature().create("feed","FluxBoundary",1);
            f.selection().named("port"); f.set("species",new int[]{1});
            f.set("J0","(w-hdot)*c");
        } else ds.feature().create("out","Outflow",1).selection().named("port");
    }

    private static void initialFields(Model m, String seed) {
        if(seed.equals(""))return;
        m.func().create("seed","Interpolation");
        m.func("seed").set("source","file");m.func("seed").set("filename",seed);
        m.func("seed").set("struct","spreadsheet");m.func("seed").set("nargs",2);
        m.func("seed").set("funcs",new String[][]{{"seedUr","1"},{"seedUz","2"},{"seedOld","3"}});
        m.func("seed").set("interp","linear");m.func("seed").set("extrap","const");m.func("seed").importData();
        String args="(r/1[m],z/1[m])";
        m.component("water").physics("spf").feature("init1").set("u_init",new String[]{
            "seedUr"+args+"*1[m/s]","0","seedUz"+args+"*1[m/s]"});
        m.component("water").physics("tds").feature("init1").set("initc","seedOld"+args+"*1[mol/m^3]");
    }

    private static void writeFields(Model m, String dest) throws IOException {
        for(String key:new String[]{"fields","diag"}) {
            for(String existing:m.result().numerical().tags())if(existing.equals(key))m.result().numerical().remove(key);
        }
        m.result().numerical().create("fields","Eval");
        NumericalFeature f=m.result().numerical("fields");
        f.set("data","dset1");
        boolean rans=m.component("water").physics("spf").getType().equals("TurbulentFlowkeps");
        f.set("expr",new String[]{"t","r","z","u","w","pWater","c",rans?"Dm+spf.muT/(rhoWater*Sct)":"Dm"});
        f.set("refine",1);
        double[][][] v=f.getData(); int[][] tri=f.getElements();
        { PrintWriter out=new PrintWriter(dest+"_fields.csv","UTF-8");
            out.println("time_s,node,r_m,z_m,u_r_m_s,u_z_m_s,p_Pa,c,D_eff_m2_s");
            for(int j=0;j<v[0].length;j++) for(int k=0;k<v[0][j].length;k++) {
                out.print(v[0][j][0]+","+k);
                for(int i=1;i<v.length;i++)out.print(","+v[i][j][k]);
                out.println();
            }
            out.close();
        }
        { PrintWriter out=new PrintWriter(dest+"_triangles.csv","UTF-8");
            out.println("n0,n1,n2");
            for(int k=0;k<tri[0].length;k++)out.println(tri[0][k]+","+tri[1][k]+","+tri[2][k]);
            out.close();
        }
        m.result().numerical().create("diag","EvalGlobal");
        NumericalFeature d=m.result().numerical("diag");d.set("data","dset1");
        // Component integration couplings in COMSOL 5.4 integrate the meridian
        // section. Include the axisymmetric Jacobian explicitly.
        d.set("expr",new String[]{"t","water.iw(2*pi*r)","water.iw(2*pi*r*c/1[mol/m^3])","water.itop(2*pi*r*w)","water.ijet(2*pi*r*(hdot-w))","water.ijet(2*pi*r*(hdot-w)*c/1[mol/m^3])","water.iring(2*pi*r*abs(w-hdot))","water.iring(2*pi*r*(w-hdot)*c/1[mol/m^3])"});
        double[][] a=d.getReal();
        { PrintWriter out=new PrintWriter(dest+"_integrals.csv","UTF-8");
            out.println("time_s,water_m3,old_m3,absolute_top_flow_m3_s,jet_relative_in_m3_s,in_advective_old_m3_s,annulus_abs_rel_m3_s,annulus_old_net_out_m3_s");
            for(int j=0;j<a[0].length;j++){
                for(int i=0;i<a.length;i++){if(i>0)out.print(",");out.print(a[i][j]);}
                out.println();
            }
            out.close();
        }
    }

    private static void plots(Model m) {
        String[] tags={"pgSpeed","pgOld"};
        String[] title={"Meridional water speed","Initial-water fraction"};
        for(int i=0;i<tags.length;i++) {
            boolean found=false;for(String existing:m.result().tags())if(existing.equals(tags[i]))found=true;
            if(found)continue;
            m.result().create(tags[i],"PlotGroup2D");
            m.result(tags[i]).label(title[i]); m.result(tags[i]).set("data","dset1");
            m.result(tags[i]).feature().create("surface","Surface");
            m.result(tags[i]).feature("surface").set("expr",i==0?"sqrt(u^2+w^2)":"c/1[mol/m^3]");
        }
    }

    public static Model run() throws Exception {
        Properties p=new Properties(); InputStream src=new FileInputStream("axis.properties"); try {p.load(src);} finally {src.close();}
        if(p.getProperty("post","false").equals("true")) {
            Model saved=ModelUtil.load("Axis",p.getProperty("mph"));
            plots(saved);writeFields(saved,p.getProperty("raw"));saved.save(p.getProperty("mph"));return saved;
        }
        boolean fill=p.getProperty("stage").equals("refill");
        Model m=ModelUtil.create("Axis");
        m.label(fill?"Axisymmetric ALE refill, transient RANS":"Axisymmetric ALE upright draw, transient laminar");
        for(String k:new String[]{"Rbody","Hbody","a","Bdepth","Vstart","Vfull","Qnom","tramp","rhoWater","visc","Dm","Sct","hmax"})
            m.param().set(k,p.getProperty(k));
        m.param().set("tpulse",p.getProperty("tpulse","1[s]"));m.param().set("Vres",p.getProperty("Vres","100[ml]"));
        boolean stopAtEnd=p.getProperty("stopAtEnd","false").equals("true");
        geometry(m,stopAtEnd);physics(m,fill,p.getProperty("scalarform","nonconservative").equals("conservative"),stopAtEnd);
        initialFields(m,p.getProperty("seed",""));
        MeshSequence mesh=m.component("water").mesh().create("mesh1");
        mesh.create("size1","Size");mesh.feature("size1").set("custom","on");
        mesh.feature("size1").set("hmax","hmax");mesh.feature("size1").set("hmin","hmax/6");mesh.feature("size1").set("hgrad",1.3);
        mesh.create("tri","FreeTri"); mesh.run();
        m.study().create("std1"); m.study("std1").create("time","Transient");
        m.study("std1").feature("time").set("tlist",p.getProperty("times"));
        m.study("std1").feature("time").set("rtol",p.getProperty("rtol"));
        m.study("std1").feature("time").set("plot","off");
        m.study("std1").createAutoSequences("all");
        m.sol("sol1").feature("t1").set("maxstepconstraintbdf","const");
        m.sol("sol1").feature("t1").set("maxstepbdf",p.getProperty("maxstep"));
        m.sol("sol1").runAll();
        plots(m);
        m.save(p.getProperty("mph"));
        writeFields(m,p.getProperty("raw"));
        m.save(p.getProperty("mph"));
        return m;
    }
    public static void main(String[] args) throws Exception {run();}
}
