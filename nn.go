package main

import (
	"fmt"
	"math/rand"
)

type Neuron struct {
	Weights []*Value
	Bias    *Value
}

func NewNeuron(nin int) *Neuron {
	Weights := make([]*Value, nin)
	for i := range nin {
		Weights[i] = NewRootValue(2*rand.Float64()-1, fmt.Sprintf("W%d", i+1))
	}
	b := NewRootValue(2*rand.Float64()-1, "b")
	return &Neuron{Weights: Weights, Bias: b}
}

func (n *Neuron) Forward(x []*Value) *Value {

	out := n.Bias
	for i := 0; i < len(x); i++ {
		weightInput := n.Weights[i].Multiply(x[i])
		out = out.Add(weightInput)
	}
	return out.Tanh()
}

func (n *Neuron) Parameters() []*Value {
	return append(n.Weights, n.Bias)
}

type Layer struct {
	Neurons []*Neuron
}

func NewLayer(nin, nout int) *Layer {
	neurons := make([]*Neuron, nout)
	for i := range nout {
		neurons[i] = NewNeuron(nin)
	}
	return &Layer{Neurons: neurons}
}

func (l *Layer) Forward(x []*Value) []*Value {
	out := make([]*Value, len(l.Neurons))
	for i, n := range l.Neurons {
		out[i] = n.Forward(x)
	}
	return out
}

func (l *Layer) Parameters() []*Value {
	var res []*Value
	for _, n := range l.Neurons {
		res = append(res, n.Parameters()...)
	}
	return res
}

type MLP struct {
	Sizes  []int
	Layers []*Layer
}

func NewMLP(nin int, sizes []int) *MLP {
	s := append([]int{nin}, sizes...)
	l := make([]*Layer, len(sizes))
	for i := range len(sizes) {
		l[i] = NewLayer(s[i], s[i+1])
	}
	return &MLP{Sizes: s, Layers: l}
}

func (l *MLP) Forward(x []*Value) []*Value {
	for i := range l.Layers {
		x = l.Layers[i].Forward(x)
	}
	return x
}

func (mlp *MLP) Parameters() []*Value {
	var res []*Value
	for _, l := range mlp.Layers {
		res = append(res, l.Parameters()...)
	}
	return res
}

func Loss(ypred, y []*Value) *Value {
	sum := NewRootValue(0, "L")
	for i := range len(y) {
		diff := ypred[i].Subtract(y[i])
		sq := diff.Power(2)
		sum = sum.Add(sq)
	}
	return sum
}
