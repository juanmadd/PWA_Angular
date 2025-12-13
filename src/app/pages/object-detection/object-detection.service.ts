import * as mobilenet from '@tensorflow-models/mobilenet';

import { Injectable, resolveForwardRef, signal } from '@angular/core';
import { Prediction } from '@pages/object-detection/models/prediction.interface';
import * as tf from '@tensorflow/tfjs';

@Injectable({
  providedIn: 'root'
})
export class ObjectDetectionService {

  //Una señal pública para saber si está en curso una predicción
  isPredecting = signal(false);

  //Privada. Almacenará el modelo MobileNet.
  private readonly _model = signal<mobilenet.MobileNet | null>(null);

  //Método para cargar el modelo. Este método cargará el modelo de MobileNet y lo almacenará en la propiedad model
  async loadModel(){
    try{
      await tf.setBackend('webgl');
      this.isPredecting.set(true);
      const loadedModel = await mobilenet.load({version: 2, alpha: 1.0});
      this._model.set(loadedModel);
      this.isPredecting.set(false);
    } catch (error){
      console.error('Error loading model', error);
    }
  }

  //Método para predecir imágenes. Predice qué objetos hay en la imagen proporcionada
  async predict(image: HTMLImageElement): Promise<Prediction[]>{
    this.isPredecting.set(true);
    try{
      await new Promise((resolve) => (image.onload = resolve));
      return await this._model()?.classify(image) ?? [];
    } catch(error){
      console.log(error);
      return []; 
    } finally {
      this.isPredecting.set(false); 
    }
  }
}
