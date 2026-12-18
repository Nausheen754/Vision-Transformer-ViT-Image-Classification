import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from predict import predict_image

root = tk.Tk()
root.title("Satellite Image Classification System")
root.geometry("1100x700")
root.configure(bg="#f4f6f9")
root.resizable(False, False)

image_path = ""

def browse_image():
    global image_path
    filename = filedialog.askopenfilename(
        title="Select Satellite Image",
        filetypes=[("Image Files","*.jpg *.jpeg *.png *.tif")]
    )
    if filename:
        image_path = filename
        selected_file.config(text=filename.split("/")[-1])
        img = Image.open(filename)
        img = img.resize((320,320))
        photo = ImageTk.PhotoImage(img)
        image_label.config(image=photo)
        image_label.image = photo

def predict():
    global image_path
    if image_path == "":
        prediction_label.config(text="Please upload an image first!", fg="red")
        confidence_label.config(text="")
        return
    prediction_label.config(text="Predicting...", fg="blue")
    root.update_idletasks()
    try:
        pred, conf = predict_image(image_path, model_var.get())
        prediction_label.config(text=f"Prediction : {pred}", fg="green")
        confidence_label.config(text=f"Confidence : {conf:.2f}%")
    except Exception as e:
        prediction_label.config(text="Prediction Failed", fg="red")
        confidence_label.config(text=str(e))

title = tk.Label(root,text="Satellite Image Classification System",
                 font=("Arial",28,"bold"),fg="#1f4e79",bg="#f4f6f9")
title.pack(pady=(20,5))

subtitle = tk.Label(root,
text="Vision Transformer & ConvNeXt Based Land Cover Classification",
font=("Arial",13),fg="gray40",bg="#f4f6f9")
subtitle.pack()

main = tk.Frame(root,bg="#f4f6f9")
main.pack(fill="both",expand=True,padx=30,pady=20)

left = tk.Frame(main,bg="white",width=450,height=520,relief="ridge",bd=2)
left.pack(side="left",padx=20)
left.pack_propagate(False)

right = tk.Frame(main,bg="white",width=500,height=520,relief="ridge",bd=2)
right.pack(side="right",padx=20)
right.pack_propagate(False)

tk.Label(left,text="Uploaded Image",font=("Arial",18,"bold"),bg="white").pack(pady=15)

image_label = tk.Label(left,bg="white")
image_label.pack(pady=10)

selected_file = tk.Label(left,text="No Image Selected",font=("Arial",11),
                         fg="green",bg="white",wraplength=380)
selected_file.pack(pady=10)

browse_btn = tk.Button(left,text="Browse Image",command=browse_image,
                       bg="#1f4e79",fg="white",
                       font=("Arial",12,"bold"),width=18,height=2)
browse_btn.pack(side="bottom",pady=20)

tk.Label(right,text="Prediction Panel",font=("Arial",18,"bold"),
         bg="white").pack(pady=20)

model_var = tk.StringVar(value="Vision Transformer")

tk.Label(right,text="Choose Model",font=("Arial",15,"bold"),
         bg="white").pack()

tk.Radiobutton(right,text="Vision Transformer",variable=model_var,
               value="Vision Transformer",bg="white",
               font=("Arial",13)).pack(anchor="w",padx=40,pady=5)

tk.Radiobutton(right,text="ConvNeXt",variable=model_var,
               value="ConvNeXt",bg="white",
               font=("Arial",13)).pack(anchor="w",padx=40)

tk.Button(right,text="Predict",command=predict,bg="#28a745",fg="white",
          font=("Arial",14,"bold"),width=18,height=2).pack(pady=30)

prediction_label = tk.Label(right,text="Prediction : -",
                            font=("Arial",16,"bold"),
                            bg="white",fg="#1f4e79")
prediction_label.pack(pady=15)

confidence_label = tk.Label(right,text="Confidence : -",
                            font=("Arial",14),bg="white")
confidence_label.pack()

root.mainloop()
