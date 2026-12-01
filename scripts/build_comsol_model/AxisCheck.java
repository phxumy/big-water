import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.Arrays;
public class AxisCheck {
 public static Model run() {
 Model m=ModelUtil.create("a");
 String[] products={"COMSOL","CFD","CHEM","MICROFLUIDICS","LLMATLAB"}; for(String k:products){try{System.out.println("PRODUCT "+k+" "+ModelUtil.hasProduct(k));}catch(Exception e){System.out.println(e);}}
 m.component().create("c",true);m.component("c").geom().create("g",2);m.component("c").geom("g").axisymmetric(true);
 for(String op:new String[]{"LaminarFlow","TurbulentFlowkeps","DilutedSpecies","LevelSet","PhaseField"}){try{String k="f"+op;m.component("c").physics().create(k,op,"g"); System.out.println("INTERFACE "+op+" OK");}catch(Exception e){System.out.println("INTERFACE "+op+" "+e);}}
 for(String op:new String[]{"PrescribedDeformation","DeformingDomain","PrescribedMeshDisplacement"}){try{String k="v"+op;m.component("c").common().create(k,op); System.out.println("COMMON "+op+" "+Arrays.toString(m.component("c").common(k).properties()));}catch(Exception e){System.out.println("COMMON "+op+" "+e);}}
 return m;
 }
 public static void main(String[] a) {run();}
}

