# micrograd-go

A Go port of Andrej Karpathy's micrograd

## Examples

```go
x1 := NewRootValue(2, "x1")
x2 := NewRootValue(0, "x2")

w1 := NewRootValue(-3, "w1")
w2 := NewRootValue(1, "w2")

b := NewRootValue(6.8813735870195432, "b")

x1w1 := x1.Multiply(w1)
x1w1.SetLabel("x1w1")

x2w2 := x2.Multiply(w2)
x2w2.SetLabel("x2w2")

x1w1x2w2 := x1w1.Add(x2w2)
x1w1x2w2.SetLabel("x1w1 + x2w2")

n := x1w1x2w2.Add(b)
n.SetLabel("x1w1 + x2w2 + b")

o := n.Tanh()
o.Backward()
fmt.Println("Result:", o)
```
```text
Result: Value 'tanh' [data: 0.71, op: tanh, grad: 1.00]
Previous Nodes:
  |-- x1w1 + x2w2 + b: 0.88 [op: +] Grad:0.50
      |-- x1w1 + x2w2: -6.00 [op: +] Grad:0.50
          |-- x1w1: -6.00 [op: *] Grad:0.50
              |-- w1: -3.00 Grad:1.00
              |-- x1: 2.00 Grad:-1.50
          |-- x2w2: 0.00 [op: *] Grad:0.50
              |-- x2: 0.00 Grad:0.50
              |-- w2: 1.00 Grad:0.00
      |-- b: 6.88 Grad:0.50
```
```go
n := NewMLP(3, []int{4, 4, 1})
xs := [][]*Value{
    {NewRootValue(2, "X1"), NewRootValue(3, "X2"), NewRootValue(-1, "X3")},
    {NewRootValue(3, "X4"), NewRootValue(-1, "X5"), NewRootValue(0.5, "X6")},
    {NewRootValue(0.5, "X7"), NewRootValue(1, "X8"), NewRootValue(1, "X9")},
    {NewRootValue(1, "X10"), NewRootValue(1, "X11"), NewRootValue(-1, "X12")},
}
ys := []*Value{NewRootValue(1, "Y1"), NewRootValue(-1, "Y2"), NewRootValue(-1, "Y3"), NewRootValue(1, "Y4")}

for k := 0; k < 100; k++ {
    ypred := make([]*Value, 4)
    for i, x := range xs {
        ypred[i] = n.Forward(x)[0]
    }
    loss := Loss(ypred, ys)

    for _, p := range n.Parameters() {
        p.Grad = 0
    }
    loss.Backward()

    for _, p := range n.Parameters() {
        p.Data += -0.1 * p.Grad
    }

    fmt.Printf("Iter: %2v, Loss: %v\n", k, loss.Data)
}
```
```text
Iter:  0, Loss: 2.4616605454664073
Iter:  1, Loss: 1.0861521081762544
Iter:  2, Loss: 0.48378602615741007
Iter:  3, Loss: 0.2067138427282824
Iter:  4, Loss: 0.12494317515348638
Iter:  5, Loss: 0.09587853286982717
Iter:  6, Loss: 0.07758180813289767
Iter:  7, Loss: 0.06493999489759339
Iter:  8, Loss: 0.055698503107347724
Iter:  9, Loss: 0.048662277202742694
```
- This is a learning project, not a production ML framework.
