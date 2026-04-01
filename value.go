package main

import (
	"fmt"
	"math"
	"strings"
)

type Set[T comparable] map[T]struct{}

func (s Set[T]) Add(val T) {
	s[val] = struct{}{}
}

func (s Set[T]) Remove(val T) {
	delete(s, val)
}

func (s Set[T]) Contains(val T) bool {
	_, exists := s[val]
	return exists
}

type Operations string

func (o Operations) String() string {
	return string(o)
}

const (
	None     Operations = "NONE"
	Add      Operations = "+"
	Div      Operations = "/"
	Multiply Operations = "*"
	Tanh     Operations = "tanh"
	Exp      Operations = "exp"
	Pow      Operations = "pow"
	Sub      Operations = "-"
)

type Value struct {
	Data     float64
	Prev     Set[*Value]
	Op       Operations
	Label    string
	Grad     float64
	backward func()
}

func (v *Value) SetLabel(label string) {
	v.Label = label
}

func (v *Value) String() string {
	labelStr := ""
	if v.Label != "" {
		labelStr = fmt.Sprintf("'%s' ", v.Label)
	}

	result := fmt.Sprintf("Value %s[data: %.2f, op: %s, grad: %.2f]", labelStr, v.Data, v.Op, v.Grad)

	if len(v.Prev) > 0 {
		result += "\nPrevious Nodes:\n"
		visited := make(Set[*Value])
		result += v.buildTree("  ", visited)
	}

	return result
}
func (v *Value) buildTree(indent string, visited Set[*Value]) string {
	var sb strings.Builder

	for p := range v.Prev {
		identifier := p.Label
		if identifier == "" {
			identifier = "unlabeled"
		}

		opStr := ""
		if p.Op != None {
			opStr = fmt.Sprintf(" [op: %s]", p.Op)
		}

		if visited.Contains(p) {
			sb.WriteString(fmt.Sprintf("%s|-- %s: %.2f%s Grad:%.2f (shared node)\n", indent, identifier, p.Data, opStr, p.Grad))
			continue
		}

		visited.Add(p)
		sb.WriteString(fmt.Sprintf("%s|-- %s: %.2f%s Grad:%.2f\n", indent, identifier, p.Data, opStr, p.Grad))

		sb.WriteString(p.buildTree(indent+"    ", visited))
	}

	return sb.String()
}

func (v *Value) Add(other any) *Value {
	val := coerce(other)
	out := NewValue(v.Data+val.Data, Add, fmt.Sprintf("%s+%v", v.Label, val.Label), v, val)
	out.backward = func() {
		v.Grad += 1 * out.Grad
		val.Grad += 1 * out.Grad
	}
	return out
}

func (v *Value) Multiply(other any) *Value {
	val := coerce(other)
	out := NewValue(v.Data*val.Data, Multiply, fmt.Sprintf("%s*%v", v.Label, val.Label), v, val)
	out.backward = func() {
		v.Grad += val.Data * out.Grad
		val.Grad += v.Data * out.Grad

	}
	return out
}

func (v *Value) Tanh() *Value {
	t := (math.Exp(2*v.Data) - 1) / (math.Exp(2*v.Data) + 1)
	out := NewValue(t, Tanh, "tanh", v)
	out.backward = func() {
		v.Grad += (1 - math.Pow(t, 2)) * out.Grad
	}
	return out
}

func (v *Value) Exponential() *Value {
	x := v.Data
	out := NewValue(math.Exp(x), Exp, "exponential", v)
	out.backward = func() {
		v.Grad += out.Grad * out.Data
	}
	return out
}

func (v *Value) Power(other float64) *Value {
	out := NewValue(math.Pow(v.Data, other), Pow, "power", v)
	out.backward = func() {
		v.Grad += other * (math.Pow(v.Data, other-1)) * out.Grad
	}
	return out
}

func (v *Value) Subtract(other any) *Value {
	val := coerce(other)
	out := v.Add(val.Multiply(-1.0))

	out.Op = Sub
	out.Label = "subtraction"
	return out
}

func (v *Value) Divide(other any) *Value {
	val := coerce(other)
	out := v.Multiply(val.Power(-1))
	out.Op = Div
	out.Label = "Division"
	return out
}

func (v *Value) Backward() {
	var topo []*Value
	visited := make(Set[*Value])

	var buildTopo func(n *Value)
	buildTopo = func(n *Value) {
		if !visited.Contains(n) {
			visited.Add(n)
			for p := range n.Prev {
				buildTopo(p)
			}
			topo = append(topo, n)
		}
	}

	buildTopo(v)

	v.Grad = 1.0
	for i := len(topo) - 1; i >= 0; i-- {
		topo[i].backward()
	}
}

func coerce(other any) *Value {
	switch val := other.(type) {
	case *Value:
		return val
	case float64:
		return NewRootValue(val, fmt.Sprintf("%.2f", val))
	case float32:
		return NewRootValue(float64(val), fmt.Sprintf("%.2f", val))
	case int:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case int8:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case int16:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case int32:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case int64:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case uint:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case uint8:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case uint16:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case uint32:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	case uint64:
		return NewRootValue(float64(val), fmt.Sprintf("%d", val))
	default:
		panic(fmt.Sprintf("Unsupported type passed to math operation: %T", other))
	}
}

func NewValue(data float64, operation Operations, label string, children ...*Value) *Value {
	set := make(Set[*Value])
	for _, child := range children {
		if child == nil {
			continue
		}
		set.Add(child)
	}
	return &Value{
		Data:     data,
		Prev:     set,
		Op:       operation,
		Label:    label,
		backward: func() {},
	}
}

func NewRootValue(data float64, label string) *Value {
	set := make(Set[*Value])
	return &Value{
		Data:     data,
		Prev:     set,
		Op:       None,
		Label:    label,
		backward: func() {},
	}
}
