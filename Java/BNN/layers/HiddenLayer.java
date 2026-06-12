package layers;

import java.io.*;
import java.util.List;
import java.util.Random;
import java.util.Stack;

public class HiddenLayer extends Layer{

    private long SEED;
    private final double leak = 0.01;

    public  double[][] _weights;
    private int _inLength;
    private int _outLength;
    private double _learningRate;

    private double[] lastOut;
    private double[] lastX1;
    static Stack<double[]> lastInputLayers = new Stack<>();
    static Stack<double[]> lastOutputLayers = new Stack<>();
    static Stack<double[][]> weights = new Stack<>();


    public HiddenLayer(int _inLength, int _outLength, long SEED, double learningRate){
        this._inLength = _inLength;
        this._outLength = _outLength;
        this.SEED = SEED;
        this._learningRate = learningRate;

        _weights = new double[_inLength][_outLength];
        //getWeightsFromFile();

         setRandomWeights();
         weights.push(_weights);
    }

    public double[] forwardPass(double[] input){

        lastInputLayers.push(input);

        double[] z = new double[_outLength];
        double[] out = new double[_outLength];

        for(int i = 0; i < _outLength; i++){
            for(int j = 0; j < _inLength; j++){
                z[i] += input[j]*_weights[j][i];
            }
            out[i] = reLu(z[i]);
        }

        lastOutputLayers.push(out);

        return out;
    }

    @Override
    public double[] getOutput(List<double[][]> input) {
        double[] vector = matrixToVector(input);
        return getOutput(vector);
    }

    @Override
    public double[] getOutput(double[] input) {
        double[] forwardPass = forwardPass(input);

        if(_nextLayer != null){
            return _nextLayer.getOutput(forwardPass);
        } else {
            return forwardPass;
        }
    }

    @Override
    public void backPropagation(double[] dEdO) {
        double dOdZ;
        double dZdW;
        double dZdOnext;
        double dOnextdZnext;
        double dEdW;
        double[] dEdWnext;
        while (!lastInputLayers.empty()) {
            double[] lastInputx = lastInputLayers.pop();
            double[] lastoutputz = lastOutputLayers.pop();
            double[][] lastWeights = weights.pop();
            for (int i = 0; i < lastInputx.length; i++) {
                for (int j = 0; j <lastoutputz.length; j++) {
                    dOdZ = derivativeReLu(lastoutputz[j]);
                    dZdW = lastInputx[i];
                    dEdW = dEdO[j] * dOdZ * dZdW;
                    lastWeights[i][j] -= _learningRate * dEdW;
                }
            }
            for (int j = 0; j < lastOutputLayers.peek().length; j++) {
                dZdOnext = lastWeights[0][j];
                dOnextdZnext = derivativeReLu(lastInputx[0]);
                dEdO[j] = dEdO[j] * dZdOnext * dOnextdZnext;
            }
        }
    }


    @Override
    public int getOutputElements() {
        return _outLength;
    }

    public void setRandomWeights(){
        Random random = new Random(SEED);

        for(int i = 0; i < _inLength; i++){
            for(int j =0; j < _outLength; j++){
                _weights[i][j] = random.nextGaussian();
            }
        }
    }

    public double reLu(double input){
        return Math.max(0.0,input);
    }

    public double derivativeReLu(double input){
        if(input <= 0){
            return leak;
        } else {
            return 1;
        }
    }

}
