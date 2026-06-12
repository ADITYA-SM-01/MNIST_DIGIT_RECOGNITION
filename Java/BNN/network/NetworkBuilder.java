package network;

import layers.*;
import layers.Layer;
import java.util.ArrayList;
import java.util.List;

public class NetworkBuilder {

    private NeuralNetwork net;
    private int _inputRows;
    private int _inputCols;
    private double _scaleFactor;

    List<Layer> _layers;

    public NetworkBuilder(int _inputRows, int _inputCols, double _scaleFactor) {
        this._inputRows = _inputRows;
        this._inputCols = _inputCols;
        this._scaleFactor = _scaleFactor;
        _layers = new ArrayList<>();
    }

    public void addHiddenLayer(int outLength, double learningRate, long SEED){
        if(_layers.isEmpty()) {
            _layers.add(new HiddenLayer(_inputCols*_inputRows, outLength, SEED, learningRate));
        } else {
            Layer prev = _layers.get(_layers.size()-1);
            _layers.add(new HiddenLayer(prev.getOutputElements(), outLength, SEED, learningRate));
        }

    }

    public NeuralNetwork build(){
        net = new NeuralNetwork(_layers, _scaleFactor);
        return net;
    }

}
