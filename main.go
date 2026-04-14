package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
)

var learningRate = 0.01

type Neuron struct {
	weight float64
	bias   float64
}

func (n *Neuron) Forward(input float64) float64 {
	return (input*n.weight + n.bias)
}

func (n *Neuron) Predict(celsius float64) float64 {
	return n.Forward(celsius / 100.0)
}

func (n *Neuron) Train(data TrainData) float64 {
	result := n.Predict(data.input)
	err := result - data.output

	weightGradient := (data.input / 100) * err
	biasGradient := err * 1.0

	n.weight = n.weight - (learningRate * weightGradient)
	n.bias = n.bias - (learningRate * biasGradient)

	return err
}

type TrainData struct {
	input  float64
	output float64
}

var snapshotFileName = "training_history.ndjson"

type Snapshot struct {
	Epoch      int     `json:"epoch"`
	Weight     float64 `json:"weight"`
	Bias       float64 `json:"bias"`
	Prediction float64 `json:"prediction"`
}

func (s *Snapshot) save(writer *bufio.Writer) error {
	data, err := json.Marshal(s)
	if err != nil {
		return err
	}

	_, err = writer.Write(append(data, '\n'))
	return err
}

func main() {
	os.Remove(snapshotFileName)
	f, err := os.OpenFile(snapshotFileName, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		panic(err)
	}

	defer f.Close()

	var writer = bufio.NewWriter(f)
	defer writer.Flush()
	n := Neuron{
		weight: 0.5,
		bias:   0.1,
	}

	trainData := []TrainData{
		{0.0, 32.0},
		{10.0, 50.0},
		{25.0, 77.0},
		{50.0, 122.0},
		{100.0, 212.0},
	}
	for i := 0; i <= 5000; i++ {

		for _, data := range trainData {
			deviation := n.Train(data)
			if i%100 == 0 {

				fmt.Printf("Epoch %d has weight %f, bias %f and  deviation %f\n", i, n.weight, n.bias, deviation)

			}
		}
		if i%100 == 0 {
			snapshot := Snapshot{
				Weight:     n.weight,
				Bias:       n.bias,
				Epoch:      i,
				Prediction: n.Predict(30.0),
			}
			snapshot.save(writer)
		}
	}

	fmt.Println("Final network answer for 30 degree Celcius is ", n.Predict(30))
	fmt.Printf("Current weight is %f and bias is %f", n.weight, n.bias)

}
