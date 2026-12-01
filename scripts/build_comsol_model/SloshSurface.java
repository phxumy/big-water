import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;

/** Extract last saved FE phase field, without solving or altering the MPH. */
public class SloshSurface {
  public static void main(String[] args) throws Exception {
    Model model=ModelUtil.load("Sample","input.mph");
    model.result().numerical().create("sample","Eval");
    NumericalFeature eval=model.result().numerical("sample");
    eval.set("data","dset1");
    eval.set("expr",new String[]{"x","y","z","1-phils"});
    eval.set("refine",1);
    double[][][] a=eval.getData();
    int k=a[0].length-1;
    PrintWriter out=new PrintWriter("field.csv","UTF-8");
    try{
      out.println("x_m,y_m,z_m,water_fraction");
      for(int i=0;i<a[0][k].length;i++)
        out.println(a[0][k][i]+","+a[1][k][i]+","+a[2][k][i]+","+a[3][k][i]);
    } finally {out.close();}
  }
}
