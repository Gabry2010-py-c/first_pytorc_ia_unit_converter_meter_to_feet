# first_pytorc_ia_unit_converter_meter_to_feet
# A neural network project that creates and trains an AI model to convert meters to feet, featuring real‑time graphical visualization
import torch
import matplotlib.pyplot as plt
import numpy as np


# Dati
x = torch.tensor([
    1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.1, 8.4, 9.0, 10.2, 11.5, 12.0, 13.7, 14.4, 15.9, 16.2,
    17.8, 18.3, 19.7, 20.0, 21.4, 22.6, 23.1, 24.9, 25.0, 26.3, 27.7, 28.4, 29.9, 30.0,
    31.6, 32.1, 33.8, 34.5, 35.2, 36.9, 37.4, 38.8, 39.5, 40.0, 41.7, 42.3, 43.9, 44.6,
    45.1, 46.8, 47.2, 48.9, 49.5, 50.0
], dtype=torch.float32).unsqueeze(1)

y = torch.tensor([
    3.9370, 8.2021, 10.1710, 15.7480, 16.4042, 20.6693, 23.2939, 27.5591, 29.5276, 33.4646,
    37.7297, 39.3701, 44.9482, 47.2441, 52.1654, 53.1496, 58.3980, 60.0394, 64.6325, 65.6168,
    70.2099, 74.1469, 75.7874, 81.6929, 82.0200, 86.2887, 90.8793, 93.1752, 98.0965, 98.4252,
    103.6740, 105.3145, 110.8926, 113.1885, 115.4844, 121.0625, 122.7030, 127.2961, 129.5920,
    131.2340, 136.8121, 138.7795, 144.0280, 146.3239, 147.9644, 153.5425, 154.8550, 160.4331,
    162.4016, 164.0420
], dtype=torch.float32).unsqueeze(1)

torch.manual_seed(42)

# Modello lineare semplice
model = torch.nn.Linear(1, 1)

# Loss e ottimizzatore
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# Storico per grafici
loss_history = []
weight_history = []
bias_history = []

# Grafici in tempo reale
plt.ion()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

epochs = 80000          
update_every = 500       

try:
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())
        weight_history.append(model.weight.detach().cpu().numpy().flatten()[0])
        bias_history.append(model.bias.detach().cpu().numpy().flatten()[0])

        if epoch % update_every == 0 or epoch == 1:
            # Grafico loss
            ax1.clear()
            ax1.plot(loss_history, color="tab:blue")
            ax1.set_title("Loss durante il training")
            ax1.set_xlabel("Epoche")
            ax1.set_ylabel("MSE Loss")
            ax1.grid(True)

            # Grafico dati e retta appresa
            ax2.clear()
            ax2.scatter(x.numpy(), y.numpy(), label="Dati reali", color="black", s=10)
            with torch.no_grad():
                y_line = model(x).detach().cpu().numpy()
            ax2.plot(x.numpy(), y_line, label="Modello", color="red")
            ax2.set_title("Modello vs dati reali")
            ax2.set_xlabel("Metri")
            ax2.set_ylabel("Piedi")
            ax2.legend()
            ax2.grid(True)

            fig.suptitle(f"Epoca {epoch}/{epochs} - Loss {loss.item():.6f}")
            plt.pause(0.001)

    



finally:
    plt.ioff()

# Risultati finali

w_val = weight_history[-1] if weight_history else model.weight.item()
b_val = bias_history[-1] if bias_history else model.bias.item()
print("Peso (moltiplicatore):", w_val)
print("Bias:", b_val)



# Grafico storia peso
fig2, (ax_b, ax_w) = plt.subplots(1, 2, figsize=(12,5))
ax_w.plot(range(len(weight_history)), weight_history, label="Peso", color="tab:orange")
ax_w.set_title("Evoluzione peso")
ax_w.set_xlabel("Epoche")
ax_w.set_ylabel("Peso")
ax_w.grid(True)
ax_w.legend()

# Grafico storia bias
ax_b.plot(range(len(bias_history)), bias_history, label="Bias", color="tab:green")
ax_b.set_title("Evoluzione bias")
ax_b.set_xlabel("Epoche")
ax_b.set_ylabel("Bias")
ax_b.grid(True)
ax_b.legend()



# Mostra anche la retta finale con i dati
fig3, ax3 = plt.subplots(figsize=(6,5))
ax3.scatter(x.numpy(), y.numpy(), label="Dati reali", color="black", s=10)
with torch.no_grad():
    y_final = model(x).detach().cpu().numpy()
ax3.plot(x.numpy(), y_final, label="Modello finale", color="red")
ax3.set_title("Modello finale vs dati")
ax3.set_xlabel("Metri")
ax3.set_ylabel("Piedi")
ax3.legend()
ax3.grid(True)


plt.show()
