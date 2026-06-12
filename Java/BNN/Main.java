import data.DataReader;
import data.Image;
import network.NetworkBuilder;
import network.NeuralNetwork;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;

import static java.util.Collections.shuffle;

public class Main {

    public static void main(String[] args)  {

        long SEED = 123;

        System.out.println("Starting data loading...");

        List<Image> imagesTest = new DataReader().readData("dataSet/mnist_test.csv");
        List<Image> imagesTrain = new DataReader().readData("dataSet/mnist_train.csv");

        System.out.println("Images Train size: " + imagesTrain.size());
        System.out.println("Images Test size: " + imagesTest.size());

        NetworkBuilder builder = new NetworkBuilder(28,28,256*100);
        builder.addHiddenLayer(10, 0.01, SEED);
        builder.addHiddenLayer(10, 0.01, SEED);

        NeuralNetwork net = builder.build();

        float rate = net.test(imagesTest);
        System.out.println("Pre training success rate: " + rate);

        int epochs = 20;
        for(int i = 0; i < epochs; i++){
            shuffle(imagesTrain);
            net.train(imagesTrain);
            rate = net.test(imagesTest);
            System.out.println("Success rate after round " + (i+1) + ": " + rate);
        }
    }
}
