/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { 
  Upload, Music, Mic, Volume2, Play, Pause, RotateCcw, Download, Sparkles, 
  Activity, VolumeX, Sliders, Gauge, Info, Check, Settings, RefreshCw, 
  AlertCircle, Trash2, HelpCircle, Flame, Plus, Minus as MinusIcon, Music4, Headphones, Disc,
  Layers
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// ==========================================
// 1. ВЫСОКОПРОИЗВОДИТЕЛЬНЫЕ DSP ФУНКЦИИ (ЧИСТЫЙ JS)
// ==========================================

/**
 * Цифровой биквадратный фильтр (IIR) для прямой обработки Float32Array.
 * Реализует классический фильтр Роберта Бристоу-Джонсона (EQ Cookbook).
 */
function applyBiquadFilter(
  input: Float32Array, 
  type: 'lowpass' | 'highpass' | 'bandpass', 
  cutoff: number, 
  sampleRate: number,
  Q: number = 0.707
): Float32Array {
  const len = input.length;
  const output = new Float32Array(len);
  
  // Расчет коэффициентов фильтра
  const w0 = (2 * Math.PI * cutoff) / sampleRate;
  const alpha = Math.sin(w0) / (2 * Q);
  const cosw0 = Math.cos(w0);

  let b0 = 0, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0;

  if (type === 'lowpass') {
    b0 = (1 - cosw0) / 2;
    b1 = 1 - cosw0;
    b2 = (1 - cosw0) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosw0;
    a2 = 1 - alpha;
  } else if (type === 'highpass') {
    b0 = (1 + cosw0) / 2;
    b1 = -(1 + cosw0);
    b2 = (1 + cosw0) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosw0;
    a2 = 1 - alpha;
  } else if (type === 'bandpass') {
    b0 = alpha;
    b1 = 0;
    b2 = -alpha;
    a0 = 1 + alpha;
    a1 = -2 * cosw0;
    a2 = 1 - alpha;
  }

  // Нормализация коэффициентов
  const nb0 = b0 / a0;
  const nb1 = b1 / a0;
  const nb2 = b2 / a0;
  const na1 = a1 / a0;
  const na2 = a2 / a0;

  // Фильтрующий цикл (высокая скорость)
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < len; i++) {
    const x0 = input[i];
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    output[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
  return output;
}

/**
 * Алгоритм автоматического определения BPM (темпа) на основе энергетических пиков.
 */
function detectBPM(buffer: AudioBuffer): number {
  const data = buffer.getChannelData(0);
  const sampleRate = buffer.sampleRate;
  
  // Анализируем только первые 40 секунд для оптимизации скорости
  const durationToAnalyze = Math.min(40, buffer.duration);
  const lengthToAnalyze = Math.floor(durationToAnalyze * sampleRate);
  
  const blockSize = 1024;
  const energies: number[] = [];
  
  for (let i = 0; i < lengthToAnalyze; i += blockSize) {
    let sum = 0;
    const limit = Math.min(i + blockSize, lengthToAnalyze);
    for (let j = i; j < limit; j++) {
      sum += data[j] * data[j];
    }
    energies.push(Math.sqrt(sum / blockSize));
  }
  
  let avgEnergy = 0;
  for (let e of energies) avgEnergy += e;
  avgEnergy /= energies.length;
  
  // Поиск пиков, превышающих среднюю энергию
  const threshold = avgEnergy * 1.4;
  const peakIndices: number[] = [];
  for (let i = 1; i < energies.length - 1; i++) {
    if (energies[i] > threshold && energies[i] > energies[i - 1] && energies[i] > energies[i + 1]) {
      peakIndices.push(i);
    }
  }
  
  if (peakIndices.length < 2) return 120; // Значение по умолчанию
  
  // Вычисляем интервалы между пиками
  const intervals: number[] = [];
  for (let i = 1; i < peakIndices.length; i++) {
    intervals.push(peakIndices[i] - peakIndices[i - 1]);
  }
  
  // Конвертируем интервалы в BPM и нормируем диапазон (65 - 170 BPM)
  const bpmEstimates = intervals.map(interval => {
    const bpm = (60 * sampleRate) / (interval * blockSize);
    let normBpm = bpm;
    while (normBpm < 65) normBpm *= 2;
    while (normBpm > 170) normBpm /= 2;
    return Math.round(normBpm);
  });
  
  // Находим моду (наиболее частый темп)
  const bins: { [key: number]: number } = {};
  bpmEstimates.forEach(bpm => {
    const b = Math.round(bpm / 2) * 2; // Округляем до четного числа
    if (b >= 60 && b <= 180) {
      bins[b] = (bins[b] || 0) + 1;
    }
  });
  
  let bestBpm = 120;
  let maxCount = 0;
  Object.keys(bins).forEach(b => {
    const bpmVal = Number(b);
    if (bins[bpmVal] > maxCount) {
      maxCount = bins[bpmVal];
      bestBpm = bpmVal;
    }
  });
  
  return bestBpm;
}

/**
 * Программное генерирование синтетического импульсного отклика для реверберации.
 * Создает красивый хвост затухания белого шума, имитирующий акустику студии.
 */
function createReverbImpulseResponse(ctx: BaseAudioContext, duration = 1.6, decay = 2.5): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const len = sampleRate * duration;
  const impulse = ctx.createBuffer(2, len, sampleRate);
  const left = impulse.getChannelData(0);
  const right = impulse.getChannelData(1);
  
  for (let i = 0; i < len; i++) {
    const percent = i / len;
    // Экспоненциальное затухание шума
    const factor = Math.exp(-percent * decay);
    left[i] = (Math.random() * 2 - 1) * factor;
    right[i] = (Math.random() * 2 - 1) * factor;
  }
  return impulse;
}

// ==========================================
// 2. WAV КОДИРОВЩИК (СТАНДАРТНЫЙ CD-КАЧЕСТВО PCM 16-BIT)
// ==========================================

function bufferToWav(buffer: AudioBuffer): Blob {
  const numOfChan = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const format = 1; // 1 = Raw PCM (16-bit integer)
  const bitDepth = 16;
  
  let result;
  if (numOfChan === 2) {
    result = interleave(buffer.getChannelData(0), buffer.getChannelData(1));
  } else {
    result = buffer.getChannelData(0);
  }
  
  const bufferLength = result.length * 2;
  const wavBuffer = new ArrayBuffer(44 + bufferLength);
  const view = new DataView(wavBuffer);
  
  /* RIFF заголовок */
  writeString(view, 0, 'RIFF');
  /* размер файла */
  view.setUint32(4, 36 + bufferLength, true);
  /* RIFF тип */
  writeString(view, 8, 'WAVE');
  /* FMT чанк */
  writeString(view, 12, 'fmt ');
  /* размер FMT чанка */
  view.setUint32(16, 16, true);
  /* формат сжатия */
  view.setUint16(20, format, true);
  /* число каналов */
  view.setUint16(22, numOfChan, true);
  /* частота дискретизации */
  view.setUint32(24, sampleRate, true);
  /* байтрейт */
  view.setUint32(28, sampleRate * numOfChan * (bitDepth / 8), true);
  /* блоковое выравнивание */
  view.setUint16(32, numOfChan * (bitDepth / 8), true);
  /* битность */
  view.setUint16(34, bitDepth, true);
  /* DATA чанк */
  writeString(view, 36, 'data');
  /* длина звуковых данных */
  view.setUint32(40, bufferLength, true);
  
  // Конвертация Float32 в PCM 16-bit
  floatTo16BitPCM(view, 44, result);
  
  return new Blob([view], { type: 'audio/wav' });
}

function interleave(inputL: Float32Array, inputR: Float32Array): Float32Array {
  const length = inputL.length + inputR.length;
  const result = new Float32Array(length);
  let index = 0;
  let inputIndex = 0;
  
  while (index < length) {
    result[index++] = inputL[inputIndex];
    result[index++] = inputR[inputIndex];
    inputIndex++;
  }
  return result;
}

function floatTo16BitPCM(output: DataView, offset: number, input: Float32Array) {
  for (let i = 0; i < input.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, input[i]));
    output.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
}

function writeString(view: DataView, offset: number, string: string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

// Тип для хранения выделенных дорожек
interface AudioStems {
  vocals: AudioBuffer;      // Изолированный вокал
  backing: AudioBuffer;     // Минусовка (Center Cut Vocal Removal + Bass Recovery)
  drums: AudioBuffer;       // Ритм-секция (низкие частоты + транзиенты высоких)
  instruments: AudioBuffer; // Мелодические инструменты без баса и вокала
}

// Интерфейс для секций/частей песни
interface SongSection {
  id: string;
  name: string;
  start: number;
  end: number;
  vocals: boolean;
  backing: boolean;
  drums: boolean;
  instruments: boolean;
}

// ==========================================
// 3. ОСНОВНОЙ КОМПОНЕНТ ПРИЛОЖЕНИЯ
// ==========================================

export default function App() {
  // Файловое состояние
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [isDecoding, setIsDecoding] = useState(false);
  const [decodingProgress, setDecodingProgress] = useState('');
  
  // Аудио-буферы и треки
  const [originalBuffer, setOriginalBuffer] = useState<AudioBuffer | null>(null);
  const [stems, setStems] = useState<AudioStems | null>(null);
  
  // Состояния воспроизведения
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  
  // Уровни громкости дорожек (от 0 до 100)
  const [volVocals, setVolVocals] = useState(100);
  const [volBacking, setVolBacking] = useState(100);
  const [volDrums, setVolDrums] = useState(100);
  const [volInstruments, setVolInstruments] = useState(100);
  const [masterVolume, setMasterVolume] = useState(80);
  
  // Состояния Solo / Mute (Поддержка Multi-Solo)
  const [soloStems, setSoloStems] = useState<{
    vocals: boolean;
    backing: boolean;
    drums: boolean;
    instruments: boolean;
  }>({
    vocals: false,
    backing: false,
    drums: false,
    instruments: false,
  });
  const [mutedStems, setMutedStems] = useState<{ [key: string]: boolean }>({
    vocals: false,
    backing: false,
    drums: false,
    instruments: false,
  });

  // Пользовательские части и секции песни (Сонг-Структор)
  const [songSections, setSongSections] = useState<SongSection[]>([]);

  // Настройка подавления эха и шумов в браузере при записи
  const [useEchoCancellation, setUseEchoCancellation] = useState<boolean>(true);

  // Ритмические данные
  const [detectedBpm, setDetectedBpm] = useState<number | null>(null);
  const [tapBpm, setTapBpm] = useState<number>(120);
  const [isMetronomeActive, setIsMetronomeActive] = useState(false);
  const [metronomeVolume, setMetronomeVolume] = useState(30);
  const [lastTapTime, setLastTapTime] = useState<number>(0);
  const [tapCount, setTapCount] = useState<number>(0);

  // Запись голоса
  const [isRecording, setIsRecording] = useState(false);
  const [recordingDuration, setRecordingDuration] = useState(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedBuffer, setRecordedBuffer] = useState<AudioBuffer | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [voiceVolume, setVoiceVolume] = useState(100);
  const [voiceLatencyOffset, setVoiceLatencyOffset] = useState(0); // в миллисекундах (-200 до +200)
  const [voiceReverb, setVoiceReverb] = useState(25); // Эффект реверберации (%)
  const [voiceEcho, setVoiceEcho] = useState(15); // Эффект эхо (%)
  const [isVoiceMuted, setIsVoiceMuted] = useState(false);

  // Ошибки и уведомления
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [isExporting, setIsExporting] = useState(false);

  // Стейт интервалов (нарезок) для каждого из 4 стемов
  const [stemFilters, setStemFilters] = useState<{
    vocals: { mode: 'always' | 'only_ranges' | 'mute_ranges'; intervals: { id: string; start: number; end: number }[] };
    backing: { mode: 'always' | 'only_ranges' | 'mute_ranges'; intervals: { id: string; start: number; end: number }[] };
    drums: { mode: 'always' | 'only_ranges' | 'mute_ranges'; intervals: { id: string; start: number; end: number }[] };
    instruments: { mode: 'always' | 'only_ranges' | 'mute_ranges'; intervals: { id: string; start: number; end: number }[] };
  }>({
    vocals: { mode: 'always', intervals: [] },
    backing: { mode: 'always', intervals: [] },
    drums: { mode: 'always', intervals: [] },
    instruments: { mode: 'always', intervals: [] },
  });

  const [activeEditingStem, setActiveEditingStem] = useState<'vocals' | 'backing' | 'drums' | 'instruments'>('vocals');

  // РЕФЫ ДЛЯ WEB AUDIO API И UI
  const audioCtxRef = useRef<AudioContext | null>(null);
  
  // Активные источники воспроизведения
  const sourcesRef = useRef<{
    vocals?: AudioBufferSourceNode;
    backing?: AudioBufferSourceNode;
    drums?: AudioBufferSourceNode;
    instruments?: AudioBufferSourceNode;
    voice?: AudioBufferSourceNode;
  }>({});
  
  // Ноды управления громкостью
  const gainsRef = useRef<{
    vocals?: GainNode;
    backing?: GainNode;
    drums?: GainNode;
    instruments?: GainNode;
    voice?: GainNode;
  }>({});

  // Ноды эффектов для голоса
  const voiceGainNodeRef = useRef<GainNode | null>(null);
  const voiceReverbNodeRef = useRef<ConvolverNode | null>(null);
  const voiceReverbGainRef = useRef<GainNode | null>(null);
  const voiceDelayNodeRef = useRef<DelayNode | null>(null);
  const voiceDelayFeedbackRef = useRef<GainNode | null>(null);
  const voiceDelayDryRef = useRef<GainNode | null>(null);
  const voiceDelayWetRef = useRef<GainNode | null>(null);

  // Общие рефы
  const masterGainRef = useRef<GainNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recordingTimerRef = useRef<NodeJS.Timeout | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const progressIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const metronomeIntervalRef = useRef<NodeJS.Timeout | null>(null);

  // Синхронизация старта
  const playbackStartCtxTimeRef = useRef<number>(0);
  const playbackStartOffsetRef = useRef<number>(0);
  const lastPlayedBeatRef = useRef<number>(-1);

  // ==========================================
  // ИНИЦИАЛИЗАЦИЯ И СБРОС АУДИОКОНТЕКСТА
  // ==========================================

  const initAudioContext = () => {
    if (!audioCtxRef.current) {
      // Поддержка кросс-браузерного AudioContext
      const AudioCtxClass = window.AudioContext || (window as any).webkitAudioContext;
      const ctx = new AudioCtxClass();
      audioCtxRef.current = ctx;

      // Нода анализатора для визуализации
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      // Мастер-громкость
      const masterGain = ctx.createGain();
      masterGain.gain.setValueAtTime(masterVolume / 100, ctx.currentTime);
      
      // Связи
      masterGain.connect(analyser);
      analyser.connect(ctx.destination);
      masterGainRef.current = masterGain;

      // Создание статических нод громкости для каждого стема
      const stemKeys: ('vocals' | 'backing' | 'drums' | 'instruments')[] = ['vocals', 'backing', 'drums', 'instruments'];
      stemKeys.forEach(key => {
        const gn = ctx.createGain();
        gn.gain.setValueAtTime(1.0, ctx.currentTime);
        gn.connect(masterGain);
        gainsRef.current[key] = gn;
      });

      // Инициализация цепи эффектов для записанного голоса
      const voiceGain = ctx.createGain();
      voiceGain.gain.setValueAtTime(voiceVolume / 100, ctx.currentTime);
      voiceGainNodeRef.current = voiceGain;

      // Создаем дилей (эхо) для голоса
      const delayNode = ctx.createDelay(1.0);
      const delayFeedback = ctx.createGain();
      const delayDry = ctx.createGain();
      const delayWet = ctx.createGain();

      delayNode.delayTime.setValueAtTime(0.35, ctx.currentTime); // 350мс slapback echo
      delayFeedback.gain.setValueAtTime(voiceEcho / 100 * 0.6, ctx.currentTime); // Гарантия отсутствия обратной петли
      
      // Петля фидбека для дилея
      delayNode.connect(delayFeedback);
      delayFeedback.connect(delayNode);

      // Громкость сухого/мокрого сигналов эха
      delayDry.gain.setValueAtTime(1.0, ctx.currentTime);
      delayWet.gain.setValueAtTime(voiceEcho / 100 * 0.8, ctx.currentTime);

      voiceGain.connect(delayDry);
      voiceGain.connect(delayNode);
      delayNode.connect(delayWet);

      delayDry.connect(masterGain);
      delayWet.connect(masterGain);

      // Рефы для динамического обновления
      voiceDelayNodeRef.current = delayNode;
      voiceDelayFeedbackRef.current = delayFeedback;
      voiceDelayDryRef.current = delayDry;
      voiceDelayWetRef.current = delayWet;

      // Создаем реверберацию (пространство)
      const reverbNode = ctx.createConvolver();
      const reverbGain = ctx.createGain();
      
      reverbNode.buffer = createReverbImpulseResponse(ctx, 1.5, 2.0);
      reverbGain.gain.setValueAtTime(voiceReverb / 100 * 0.7, ctx.currentTime);

      // Соединение реверберации параллельно
      voiceGain.connect(reverbNode);
      reverbNode.connect(reverbGain);
      reverbGain.connect(masterGain);

      voiceReverbNodeRef.current = reverbNode;
      voiceReverbGainRef.current = reverbGain;
    }
  };

  // Сброс всех активных звуков
  const stopAllAudioNodes = () => {
    Object.keys(sourcesRef.current).forEach((key) => {
      const src = sourcesRef.current[key as keyof typeof sourcesRef.current];
      if (src) {
        try {
          src.stop();
        } catch (e) {}
      }
    });
    sourcesRef.current = {};
  };

  // ==========================================
  // ВЫРЕЗЫ, ИНТЕРВАЛЫ И СЕКЦИИ ПО ТАЙМЛАЙНУ
  // ==========================================

  const isStemActiveAtTime = useCallback((key: 'vocals' | 'backing' | 'drums' | 'instruments', time: number) => {
    // 1. Сначала проверяем, попадает ли текущее время в какую-либо секцию песни (Arranger)
    const activeSection = songSections.find(sec => time >= sec.start && time <= sec.end);
    if (activeSection) {
      // Если время внутри секции, активность определяется чекбоксом этой секции
      return activeSection[key];
    }

    // 2. Если секция не найдена, работает обычный интеллектуальный нарезчик дорожек
    const filter = stemFilters[key];
    if (filter.mode === 'always') return true;
    
    const inAnyInterval = filter.intervals.some(inv => time >= inv.start && time <= inv.end);
    
    if (filter.mode === 'only_ranges') {
      return inAnyInterval;
    } else {
      return !inAnyInterval;
    }
  }, [stemFilters, songSections]);

  const handleAddInterval = (key: 'vocals' | 'backing' | 'drums' | 'instruments') => {
    setStemFilters(prev => {
      const current = prev[key];
      const start = Math.floor(currentTime);
      const end = Math.min(Math.floor(duration || 120), start + 10);
      
      const newInterval = {
        id: Math.random().toString(36).substring(2, 11),
        start: start,
        end: end
      };
      
      return {
        ...prev,
        [key]: {
          ...current,
          intervals: [...current.intervals, newInterval].sort((a, b) => a.start - b.start)
        }
      };
    });
  };

  const handleRemoveInterval = (key: 'vocals' | 'backing' | 'drums' | 'instruments', id: string) => {
    setStemFilters(prev => {
      const current = prev[key];
      return {
        ...prev,
        [key]: {
          ...current,
          intervals: current.intervals.filter(inv => inv.id !== id)
        }
      };
    });
  };

  const handleSetFilterMode = (key: 'vocals' | 'backing' | 'drums' | 'instruments', mode: 'always' | 'only_ranges' | 'mute_ranges') => {
    setStemFilters(prev => {
      return {
        ...prev,
        [key]: {
          ...prev[key],
          mode: mode
        }
      };
    });
  };

  // Методы для управления частями и секциями песни
  const handleAddSection = () => {
    const start = Math.floor(currentTime);
    const end = Math.min(Math.floor(duration || 120), start + 20);
    const id = `sec-${Math.random().toString(36).substring(2, 9)}`;
    const newSection: SongSection = {
      id,
      name: `Часть ${songSections.length + 1}`,
      start,
      end,
      vocals: true,
      backing: true,
      drums: true,
      instruments: true
    };
    setSongSections(prev => [...prev, newSection].sort((a, b) => a.start - b.start));
  };

  const handleAutoGenerateSections = () => {
    const songLen = duration || 120;
    const part = Math.floor(songLen / 4);
    const templates: SongSection[] = [
      {
        id: 'sec-intro',
        name: '🌅 Вступление (Intro)',
        start: 0,
        end: part,
        vocals: false,
        backing: true,
        drums: false,
        instruments: true
      },
      {
        id: 'sec-verse',
        name: '🎤 Куплет 1 (Verse 1)',
        start: part,
        end: part * 2,
        vocals: true,
        backing: true,
        drums: true,
        instruments: true
      },
      {
        id: 'sec-chorus',
        name: '🔥 Припев 1 (Chorus 1)',
        start: part * 2,
        end: part * 3,
        vocals: true,
        backing: true,
        drums: true,
        instruments: true
      },
      {
        id: 'sec-outro',
        name: '🎸 Финал / Проигрыш (Outro)',
        start: part * 3,
        end: Math.floor(songLen),
        vocals: false,
        backing: true,
        drums: true,
        instruments: true
      }
    ];
    setSongSections(templates);
  };

  const handleUpdateSectionField = <K extends keyof SongSection>(id: string, field: K, value: SongSection[K]) => {
    setSongSections(prev => prev.map(sec => {
      if (sec.id === id) {
        let updated = { ...sec, [field]: value };
        if (field === 'start' && Number(updated.start) > Number(updated.end)) {
          updated.end = updated.start;
        }
        if (field === 'end' && Number(updated.end) < Number(updated.start)) {
          updated.start = updated.end;
        }
        return updated;
      }
      return sec;
    }).sort((a, b) => a.start - b.start));
  };

  const handleRemoveSection = (id: string) => {
    setSongSections(prev => prev.filter(sec => sec.id !== id));
  };

  const handleClearAllSections = () => {
    setSongSections([]);
  };

  const handleUpdateIntervalTime = (
    key: 'vocals' | 'backing' | 'drums' | 'instruments', 
    id: string, 
    field: 'start' | 'end', 
    value: number
  ) => {
    setStemFilters(prev => {
      const current = prev[key];
      const updatedIntervals = current.intervals.map(inv => {
        if (inv.id === id) {
          let updated = { ...inv, [field]: value };
          if (field === 'start' && updated.start > updated.end) {
            updated.end = updated.start;
          }
          if (field === 'end' && updated.end < updated.start) {
            updated.start = updated.end;
          }
          return updated;
        }
        return inv;
      });
      return {
        ...prev,
        [key]: {
          ...current,
          intervals: updatedIntervals.sort((a, b) => a.start - b.start)
        }
      };
    });
  };

  // ==========================================
  // СИНХРОНИЗАЦИЯ СТЕЙТА ГРОМКОСТИ С НОДАМИ
  // ==========================================

  const updateLiveGains = useCallback((time: number) => {
    if (!audioCtxRef.current) return;
    const ctx = audioCtxRef.current;

    const calculateGain = (key: 'vocals' | 'backing' | 'drums' | 'instruments', defaultVol: number) => {
      const isAnySoloActive = soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments;
      if (isAnySoloActive && !soloStems[key]) return 0;
      if (mutedStems[key]) return 0;
      
      // Динамическая проверка вырезов по таймлайну
      if (!isStemActiveAtTime(key, time)) return 0;
      
      return defaultVol / 100;
    };

    gainsRef.current.vocals?.gain.setTargetAtTime(calculateGain('vocals', volVocals), ctx.currentTime, 0.02);
    gainsRef.current.backing?.gain.setTargetAtTime(calculateGain('backing', volBacking), ctx.currentTime, 0.02);
    gainsRef.current.drums?.gain.setTargetAtTime(calculateGain('drums', volDrums), ctx.currentTime, 0.02);
    gainsRef.current.instruments?.gain.setTargetAtTime(calculateGain('instruments', volInstruments), ctx.currentTime, 0.02);
  }, [volVocals, volBacking, volDrums, volInstruments, soloStems, mutedStems, isStemActiveAtTime]);

  // Обновляем громкость при изменении настроек микшера или фильтров на текущем времени
  useEffect(() => {
    updateLiveGains(currentTime);
  }, [volVocals, volBacking, volDrums, volInstruments, soloStems, mutedStems, stemFilters, updateLiveGains, currentTime]);

  // Обновление мастер-громкости
  useEffect(() => {
    if (masterGainRef.current && audioCtxRef.current) {
      masterGainRef.current.gain.setTargetAtTime(masterVolume / 100, audioCtxRef.current.currentTime, 0.02);
    }
  }, [masterVolume]);

  // Обновление параметров голоса
  useEffect(() => {
    if (!audioCtxRef.current) return;
    const ctx = audioCtxRef.current;
    const currentVol = isVoiceMuted ? 0 : voiceVolume / 100;
    voiceGainNodeRef.current?.gain.setTargetAtTime(currentVol, ctx.currentTime, 0.02);
  }, [voiceVolume, isVoiceMuted]);

  useEffect(() => {
    if (!audioCtxRef.current) return;
    const ctx = audioCtxRef.current;
    
    // Реверберация
    const wetReverb = (voiceReverb / 100) * 0.7;
    voiceReverbGainRef.current?.gain.setTargetAtTime(wetReverb, ctx.currentTime, 0.05);
  }, [voiceReverb]);

  useEffect(() => {
    if (!audioCtxRef.current) return;
    const ctx = audioCtxRef.current;

    // Дилей эхо
    const wetEcho = (voiceEcho / 100) * 0.8;
    const feedbackEcho = (voiceEcho / 100) * 0.65;
    
    voiceDelayWetRef.current?.gain.setTargetAtTime(wetEcho, ctx.currentTime, 0.05);
    voiceDelayFeedbackRef.current?.gain.setTargetAtTime(feedbackEcho, ctx.currentTime, 0.05);
  }, [voiceEcho]);

  // ==========================================
  // ОБРАБОТКА И РАЗДЕЛЕНИЕ ЗВУКА (DSP)
  // ==========================================

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setErrorMessage(null);
    setSuccessMessage(null);
    setAudioFile(file);
    setIsDecoding(true);
    setDecodingProgress('Инициализация аудиосистемы...');

    try {
      // Сброс текущего состояния
      setIsPlaying(false);
      stopAllAudioNodes();
      setOriginalBuffer(null);
      setStems(null);
      setRecordedBuffer(null);
      setRecordedBlob(null);
      setRecordedUrl(null);
      setCurrentTime(0);

      // Шаг 1: Инициализируем аудиоконтекст
      initAudioContext();
      const ctx = audioCtxRef.current!;

      setDecodingProgress('Чтение музыкального файла...');
      const arrayBuffer = await file.arrayBuffer();

      setDecodingProgress('Декодирование сжатого аудио (MP3/WAV/AAC)...');
      const decodedBuffer = await ctx.decodeAudioData(arrayBuffer);
      setOriginalBuffer(decodedBuffer);
      setDuration(decodedBuffer.duration);

      const sampleRate = decodedBuffer.sampleRate;
      const len = decodedBuffer.length;
      
      // Получаем каналы (Left и Right)
      setDecodingProgress('Анализ частотного спектра каналов...');
      let L = decodedBuffer.getChannelData(0);
      let R = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : new Float32Array(L);

      // Ссылка на общий моно канал для определенных фильтров
      const mono = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        mono[i] = (L[i] + R[i]) / 2;
      }

      // Определение BPM
      setDecodingProgress('Определение темпа (BPM)...');
      const bpm = detectBPM(decodedBuffer);
      setDetectedBpm(bpm);
      setTapBpm(bpm);

      // --- ДОРОЖКА 1: ВОКАЛ ---
      // Изолируем голос с помощью полосового фильтра на центральном моно канале
      setDecodingProgress('Экстракция центрального канала вокала...');
      const vocalHp = applyBiquadFilter(mono, 'highpass', 240, sampleRate, 0.8);
      const vocalFiltered = applyBiquadFilter(vocalHp, 'lowpass', 3200, sampleRate, 0.8);

      const vocalsBuf = ctx.createBuffer(2, len, sampleRate);
      vocalsBuf.copyToChannel(vocalFiltered, 0);
      vocalsBuf.copyToChannel(vocalFiltered, 1);

      // --- ДОРОЖКА 2: МИНУСОВКА (BACKING) ---
      // Подавление вокала методом вычитания фаз (Left - Right)
      // Плюс программный возврат плотного баса (Lowpass <140Hz), чтобы минусовка не звучала плоско!
      setDecodingProgress('Глубокое подавление вокала и возврат басов...');
      const bassSignal = applyBiquadFilter(mono, 'lowpass', 140, sampleRate, 1.0);
      
      const L_backing = new Float32Array(len);
      const R_backing = new Float32Array(len);

      for (let i = 0; i < len; i++) {
        const sideDiff = L[i] - R[i];
        // Микс разницы каналов и возвращенного баса
        L_backing[i] = (sideDiff + bassSignal[i]) * 0.75;
        R_backing[i] = (-sideDiff + bassSignal[i]) * 0.75;
      }

      const backingBuf = ctx.createBuffer(2, len, sampleRate);
      backingBuf.copyToChannel(L_backing, 0);
      backingBuf.copyToChannel(R_backing, 1);

      // --- ДОРОЖКА 3: УДАРНЫЕ / РИТМ (DRUMS) ---
      // Вырезаем мощный саб-бас и пинающий кик (Lowpass < 110Hz) 
      // И добавляем верха щелчков хай-хэтов (> 8500Hz) для упругого ритма
      setDecodingProgress('Выделение ритмических ударных (бас + тарелки)...');
      const drumsBass = applyBiquadFilter(mono, 'lowpass', 110, sampleRate, 1.2);
      const drumsCymbals = applyBiquadFilter(mono, 'highpass', 8500, sampleRate, 0.9);

      const L_drums = new Float32Array(len);
      const R_drums = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const composite = drumsBass[i] * 1.3 + drumsCymbals[i] * 0.45;
        L_drums[i] = composite;
        R_drums[i] = composite;
      }

      const drumsBuf = ctx.createBuffer(2, len, sampleRate);
      drumsBuf.copyToChannel(L_drums, 0);
      drumsBuf.copyToChannel(R_drums, 1);

      // --- ДОРОЖКА 4: ИНСТРУМЕНТЫ / МЕЛОДИЯ ---
      // Берем очищенную от вокала минусовку и фильтруем низкие частоты (> 180Hz)
      // Чтобы убрать кики и бас. Получаем чистые клавишные, гитары и синтезаторы!
      setDecodingProgress('Разделение синтезаторов и мелодических инструментов...');
      const L_inst = applyBiquadFilter(L_backing, 'highpass', 180, sampleRate, 0.75);
      const R_inst = applyBiquadFilter(R_backing, 'highpass', 180, sampleRate, 0.75);

      const instrumentsBuf = ctx.createBuffer(2, len, sampleRate);
      instrumentsBuf.copyToChannel(L_inst, 0);
      instrumentsBuf.copyToChannel(R_inst, 1);

      // Записываем стемы в стейт
      setStems({
        vocals: vocalsBuf,
        backing: backingBuf,
        drums: drumsBuf,
        instruments: instrumentsBuf
      });

      setSuccessMessage('Песня успешно разложена на 4 дорожки (Сплиттер готов)!');
      setIsDecoding(false);
    } catch (err: any) {
      console.error(err);
      setErrorMessage(`Ошибка декодирования аудио: ${err.message || err}`);
      setIsDecoding(false);
    }
  };

  // ==========================================
  // ТАКТ, РИТМ И РУЧНОЙ TAP TEMPO
  // ==========================================

  const handleTapTempo = () => {
    const now = Date.now();
    if (lastTapTime === 0) {
      setLastTapTime(now);
      setTapCount(1);
      return;
    }

    const diff = now - lastTapTime;
    // Сбросить, если прошло более 2.5 секунд с последнего нажатия
    if (diff > 2500) {
      setLastTapTime(now);
      setTapCount(1);
      return;
    }

    const calculatedBpm = Math.round(60000 / diff);
    if (calculatedBpm >= 50 && calculatedBpm <= 220) {
      setTapBpm((prev) => {
        // Усреднение для плавности
        if (tapCount === 1) return calculatedBpm;
        return Math.round((prev * 2 + calculatedBpm) / 3);
      });
      setTapCount((prev) => prev + 1);
    }
    setLastTapTime(now);
  };

  const handleBpmIncrement = (amount: number) => {
    setTapBpm((prev) => Math.max(40, Math.min(240, prev + amount)));
  };

  // ==========================================
  // СИСТЕМА УПРАВЛЕНИЯ СИНХРОННЫМ ПЛЕЕРОМ
  // ==========================================

  const startStemsPlayback = (offsetTime: number) => {
    if (!audioCtxRef.current || !stems) return;
    const ctx = audioCtxRef.current;

    if (ctx.state === 'suspended') {
      ctx.resume();
    }

    // Очищаем старые активные ноды перед стартом
    stopAllAudioNodes();

    const stemKeys: ('vocals' | 'backing' | 'drums' | 'instruments')[] = ['vocals', 'backing', 'drums', 'instruments'];
    const startTime = ctx.currentTime + 0.05; // 50ms буфер синхронизации

    // 1. Создаем и запускаем исходные дорожки
    stemKeys.forEach(key => {
      const buffer = stems[key];
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.setValueAtTime(playbackRate, ctx.currentTime);
      
      const gainNode = gainsRef.current[key];
      if (gainNode) {
        source.connect(gainNode);
      }

      if (offsetTime < duration) {
        source.start(startTime, offsetTime);
      }
      sourcesRef.current[key] = source;
    });

    // 2. Создаем и запускаем записанный вокал (если есть)
    if (recordedBuffer) {
      const voiceSource = ctx.createBufferSource();
      voiceSource.buffer = recordedBuffer;
      voiceSource.playbackRate.setValueAtTime(playbackRate, ctx.currentTime);
      
      if (voiceGainNodeRef.current) {
        voiceSource.connect(voiceGainNodeRef.current);
      }

      // Вычисляем корректное смещение с учетом задержки latencyOffset
      // voiceLatencyOffset в мс, переводим в секунды
      const voiceOffset = offsetTime + (voiceLatencyOffset / 1000);
      
      if (voiceOffset >= 0 && voiceOffset < recordedBuffer.duration) {
        voiceSource.start(startTime, voiceOffset);
      } else if (voiceOffset < 0) {
        // Если смещение отрицательное, откладываем старт голоса на соответствующее время
        voiceSource.start(startTime + Math.abs(voiceOffset));
      }
      sourcesRef.current.voice = voiceSource;
    }

    // Запоминаем маркеры времени старта
    playbackStartCtxTimeRef.current = ctx.currentTime;
    playbackStartOffsetRef.current = offsetTime;
    setCurrentTime(offsetTime);
    setIsPlaying(true);

    // Интервал для обновления ползунка таймлайна
    if (progressIntervalRef.current) clearInterval(progressIntervalRef.current);
    progressIntervalRef.current = setInterval(() => {
      const elapsed = (ctx.currentTime - playbackStartCtxTimeRef.current) * playbackRate;
      const current = playbackStartOffsetRef.current + elapsed;
      
      if (current >= duration) {
        // Конец трека
        setIsPlaying(false);
        setCurrentTime(0);
        stopAllAudioNodes();
        if (progressIntervalRef.current) clearInterval(progressIntervalRef.current);
      } else {
        setCurrentTime(current);
        updateLiveGains(current);
      }
    }, 50);
  };

  const pausePlayback = () => {
    if (progressIntervalRef.current) clearInterval(progressIntervalRef.current);
    stopAllAudioNodes();
    setIsPlaying(false);
  };

  const togglePlay = () => {
    if (isPlaying) {
      pausePlayback();
    } else {
      startStemsPlayback(currentTime);
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = parseFloat(e.target.value);
    setCurrentTime(val);
    if (isPlaying) {
      startStemsPlayback(val);
    }
  };

  // Изменение скорости воспроизведения
  const handlePlaybackRateChange = (rate: number) => {
    setPlaybackRate(rate);
    if (isPlaying) {
      // Чтобы изменить скорость на лету, перезапускаем на текущей секунде
      startStemsPlayback(currentTime);
    }
  };

  // Сброс дорожки в начало
  const handleReset = () => {
    setCurrentTime(0);
    if (isPlaying) {
      startStemsPlayback(0);
    }
  };

  // Очистить текущий проект
  const handleResetProject = () => {
    pausePlayback();
    setAudioFile(null);
    setOriginalBuffer(null);
    setStems(null);
    setRecordedBuffer(null);
    setRecordedBlob(null);
    setRecordedUrl(null);
    setCurrentTime(0);
    setDetectedBpm(null);
    setSuccessMessage(null);
    setErrorMessage(null);
  };

  // ==========================================
  // МЕТРОНОМ (ПРОГРАММНЫЙ КЛИК)
  // ==========================================

  const playMetronomeBeep = (freq: number) => {
    if (!audioCtxRef.current || isExporting) return;
    const ctx = audioCtxRef.current;
    
    const osc = ctx.createOscillator();
    const gainNode = ctx.createGain();
    
    osc.connect(gainNode);
    gainNode.connect(ctx.destination);
    
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    
    // Громкость щелчка
    gainNode.gain.setValueAtTime(metronomeVolume / 100 * 0.25, ctx.currentTime);
    // Быстрое экспоненциальное затухание
    gainNode.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.08);
    
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.1);
  };

  // Следим за ударами такта во время воспроизведения для запуска звуков метронома
  useEffect(() => {
    if (!isPlaying || !isMetronomeActive || !tapBpm) return;
    
    const beatDuration = 60 / tapBpm;
    // Определяем на каком мы сейчас бите
    const currentBeat = Math.floor(currentTime / beatDuration);
    
    if (currentBeat !== lastPlayedBeatRef.current) {
      lastPlayedBeatRef.current = currentBeat;
      // Сильный щелчок на 1 долю (каждые 4 доли)
      const isDownbeat = currentBeat % 4 === 0;
      playMetronomeBeep(isDownbeat ? 1000 : 700);
    }
  }, [currentTime, isPlaying, isMetronomeActive, tapBpm]);

  // ==========================================
  // ОРИГИНАЛЬНАЯ ЗАПИСЬ ГОЛОСА ЧЕРЕЗ МИКРОФОН
  // ==========================================

  const startVoiceRecording = async () => {
    setErrorMessage(null);
    setSuccessMessage(null);

    try {
      // Инициализируем аудиоконтекст для записи
      initAudioContext();
      
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          echoCancellation: useEchoCancellation,
          noiseSuppression: useEchoCancellation,
          autoGainControl: useEchoCancellation,
        } 
      });
      mediaRecorderRef.current = new MediaRecorder(stream);
      audioChunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorderRef.current.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        setRecordedBlob(audioBlob);
        
        const url = URL.createObjectURL(audioBlob);
        setRecordedUrl(url);

        // Декодируем записанный голос в AudioBuffer для идеальной синхронизации
        try {
          const arrayBuf = await audioBlob.arrayBuffer();
          if (audioCtxRef.current) {
            const decodedVoice = await audioCtxRef.current.decodeAudioData(arrayBuf);
            setRecordedBuffer(decodedVoice);
            setRecordingDuration(decodedVoice.duration);
            setSuccessMessage('Запись голоса завершена! Настройте задержку и эффекты ниже.');
          }
        } catch (e) {
          console.error(e);
          setErrorMessage('Не удалось обработать формат записи голоса. Попробуйте еще раз.');
        }

        // Выключаем стрим микрофона
        stream.getTracks().forEach(track => track.stop());
      };

      // Включаем запись и параллельное проигрывание минусовки
      audioChunksRef.current = [];
      setIsRecording(true);
      
      // Начинаем воспроизведение минусовки с нуля
      setCurrentTime(0);
      startStemsPlayback(0);

      mediaRecorderRef.current.start();
    } catch (err: any) {
      console.error(err);
      setErrorMessage(`Ошибка доступа к микрофону: ${err.message || 'Разрешение отклонено'}`);
      setIsRecording(false);
    }
  };

  const stopVoiceRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      pausePlayback();
    }
  };

  const handleDeleteVoice = () => {
    setRecordedBlob(null);
    setRecordedBuffer(null);
    setRecordedUrl(null);
    setSuccessMessage('Записанный голос удален.');
  };

  // ==========================================
  // КРАСИВЫЙ ВИЗУАЛИЗАТОР СПЕКТРА НА CANVAS
  // ==========================================

  const drawVisualizer = useCallback(() => {
    if (!canvasRef.current || !analyserRef.current) {
      animationFrameRef.current = requestAnimationFrame(drawVisualizer);
      return;
    }

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d')!;
    const analyser = analyserRef.current;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    
    // Получаем спектральные частоты
    analyser.getByteFrequencyData(dataArray);

    const width = canvas.width;
    const height = canvas.height;

    // Очищаем холст градиентным фоном
    ctx.fillStyle = 'rgba(5, 5, 7, 0.25)';
    ctx.fillRect(0, 0, width, height);

    // Рисуем футуристический неоновый спектроанализатор
    const barWidth = (width / bufferLength) * 1.5;
    let barHeight;
    let x = 0;

    for (let i = 0; i < bufferLength; i++) {
      barHeight = dataArray[i];

      // Окраска: бирюзовый переходит в фиолетовый
      const percent = i / bufferLength;
      const r = Math.floor(6 + percent * 135);
      const g = Math.floor(182 - percent * 90);
      const b = Math.floor(212 + percent * 40);

      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${isPlaying ? 0.95 : 0.2})`;

      // Рисуем закругленные полоски спектра
      const drawnHeight = (barHeight / 255) * height * 0.9;
      ctx.fillRect(x, height - drawnHeight, barWidth - 1, drawnHeight);

      // Маленькая светящаяся точка наверху полоски
      if (isPlaying && drawnHeight > 5) {
        ctx.fillStyle = `rgba(34, 211, 238, 0.8)`;
        ctx.fillRect(x, height - drawnHeight - 2, barWidth - 1, 2);
      }

      x += barWidth;
    }

    // Если ничего не играет, рисуем плавную синусоидальную волну ожидания
    if (!isPlaying) {
      ctx.beginPath();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.3)';
      const waveTime = Date.now() * 0.003;
      
      for (let i = 0; i < width; i++) {
        const y = height / 2 + Math.sin(i * 0.02 + waveTime) * 8;
        if (i === 0) ctx.moveTo(i, y);
        else ctx.lineTo(i, y);
      }
      ctx.stroke();
    }

    animationFrameRef.current = requestAnimationFrame(drawVisualizer);
  }, [isPlaying]);

  useEffect(() => {
    animationFrameRef.current = requestAnimationFrame(drawVisualizer);
    return () => {
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    };
  }, [drawVisualizer]);

  // ==========================================
  // СВЕДЕНИЕ И ЭКСПОРТ ГОТОВОЙ ПЕСНИ В WAV
  // ==========================================

  // Планировщик громкости дорожек на таймлайне для Offline Audio Context
  const scheduleStemGain = (
    gainNode: GainNode, 
    key: 'vocals' | 'backing' | 'drums' | 'instruments', 
    targetVol: number, 
    finalDuration: number
  ) => {
    if (targetVol === 0) {
      gainNode.gain.setValueAtTime(0, 0);
      return;
    }

    // Собираем все временные точки изменения состояния
    const timePointsSet = new Set<number>([0, finalDuration]);
    
    // Границы интервалов фильтра дорожки
    const filter = stemFilters[key];
    if (filter.mode !== 'always') {
      filter.intervals.forEach(inv => {
        if (inv.start > 0 && inv.start < finalDuration) timePointsSet.add(inv.start);
        if (inv.end > 0 && inv.end < finalDuration) timePointsSet.add(inv.end);
      });
    }

    // Границы секций песни
    songSections.forEach(sec => {
      if (sec.start > 0 && sec.start < finalDuration) timePointsSet.add(sec.start);
      if (sec.end > 0 && sec.end < finalDuration) timePointsSet.add(sec.end);
    });

    const timePoints = Array.from(timePointsSet).sort((a, b) => a - b);
    const rampTime = 0.015; // 15 мс для очень плавных переходов без щелчков

    // Начальное состояние на t = 0
    const firstMid = timePoints.length > 1 ? (timePoints[0] + timePoints[1]) / 2 : 0.1;
    const initialActive = isStemActiveAtTime(key, firstMid);
    gainNode.gain.setValueAtTime(initialActive ? targetVol : 0, 0);

    // Планируем переходы на каждой границе
    for (let i = 1; i < timePoints.length - 1; i++) {
      const t = timePoints[i];
      const prevMid = (timePoints[i - 1] + t) / 2;
      const nextMid = (t + timePoints[i + 1]) / 2;

      const wasActive = isStemActiveAtTime(key, prevMid);
      const isActive = isStemActiveAtTime(key, nextMid);

      if (wasActive !== isActive) {
        const nextVol = isActive ? targetVol : 0;
        // Плавно переходим к новой громкости
        gainNode.gain.setValueAtTime(wasActive ? targetVol : 0, Math.max(0, t - rampTime));
        gainNode.gain.linearRampToValueAtTime(nextVol, t);
      }
    }
  };

  const exportMixedTrack = async () => {
    if (!stems || !audioCtxRef.current) return;
    setIsExporting(true);
    setErrorMessage(null);
    setSuccessMessage(null);

    // Пауза перед экспортом
    pausePlayback();

    const sampleRate = audioCtxRef.current.sampleRate;
    // Продолжительность микса определяется максимальной длительностью треков
    const finalDuration = Math.max(duration, recordedBuffer ? recordedBuffer.duration + Math.max(0, voiceLatencyOffset / 1000) : 0);
    const renderLength = Math.floor(finalDuration * sampleRate);

    try {
      // Инициализируем Offline Audio Context для сверхбыстрого рендеринга без задержек
      const offlineCtx = new OfflineAudioContext(2, renderLength, sampleRate);

      // Мастер-громкость в рендере
      const renderMasterGain = offlineCtx.createGain();
      renderMasterGain.gain.setValueAtTime(masterVolume / 100, 0);
      renderMasterGain.connect(offlineCtx.destination);

      const stemKeys: ('vocals' | 'backing' | 'drums' | 'instruments')[] = ['vocals', 'backing', 'drums', 'instruments'];
      
      const calculateGain = (key: 'vocals' | 'backing' | 'drums' | 'instruments', defaultVol: number) => {
        const isAnySoloActive = soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments;
        if (isAnySoloActive && !soloStems[key]) return 0;
        if (mutedStems[key]) return 0;
        return defaultVol / 100;
      };

      // Воссоздаем дорожки Сплиттера в офлайн-контексте
      stemKeys.forEach(key => {
        const buffer = stems[key];
        const gainVal = calculateGain(key, 
          key === 'vocals' ? volVocals : 
          key === 'backing' ? volBacking : 
          key === 'drums' ? volDrums : volInstruments
        );

        if (gainVal > 0) {
          const source = offlineCtx.createBufferSource();
          source.buffer = buffer;
          
          const gainNode = offlineCtx.createGain();
          
          // Применяем планировщик громкости с учетом нарезок
          scheduleStemGain(gainNode, key, gainVal, finalDuration);
          
          source.connect(gainNode);
          gainNode.connect(renderMasterGain);
          source.start(0);
        }
      });

      // Воссоздаем записанный вокал с эффектами в офлайн-контексте
      if (recordedBuffer && !isVoiceMuted && voiceVolume > 0) {
        const voiceSource = offlineCtx.createBufferSource();
        voiceSource.buffer = recordedBuffer;

        const voiceGainNode = offlineCtx.createGain();
        voiceGainNode.gain.setValueAtTime(voiceVolume / 100, 0);

        // Реверберация
        const reverbNode = offlineCtx.createConvolver();
        reverbNode.buffer = createReverbImpulseResponse(offlineCtx, 1.5, 2.0);
        const reverbGainNode = offlineCtx.createGain();
        reverbGainNode.gain.setValueAtTime((voiceReverb / 100) * 0.7, 0);

        // Эхо (дилей)
        const delayNode = offlineCtx.createDelay(1.0);
        delayNode.delayTime.setValueAtTime(0.35, 0);
        const delayFeedbackNode = offlineCtx.createGain();
        delayFeedbackNode.gain.setValueAtTime((voiceEcho / 100) * 0.65, 0);
        const delayWetNode = offlineCtx.createGain();
        delayWetNode.gain.setValueAtTime((voiceEcho / 100) * 0.8, 0);

        // Соединяем эффекты для голоса
        voiceSource.connect(voiceGainNode);

        // Цепь дилея
        delayNode.connect(delayFeedbackNode);
        delayFeedbackNode.connect(delayNode);
        
        voiceGainNode.connect(delayNode);
        delayNode.connect(delayWetNode);

        // Цепь реверберации
        voiceGainNode.connect(reverbNode);
        reverbNode.connect(reverbGainNode);

        // Всё сводим на мастер-выход
        voiceGainNode.connect(renderMasterGain); // сухой
        delayWetNode.connect(renderMasterGain);  // мокрое эхо
        reverbGainNode.connect(renderMasterGain); // мокрая реверберация

        // Старт голоса с задержкой (latency Offset)
        const startTime = Math.max(0, voiceLatencyOffset / 1000);
        voiceSource.start(startTime);
      }

      // Запуск высокоскоростного офлайн-рендеринга
      const renderedBuffer = await offlineCtx.startRendering();

      // Кодирование результата в WAV файл
      const wavBlob = bufferToWav(renderedBuffer);
      const downloadUrl = URL.createObjectURL(wavBlob);

      // Скачивание
      const a = document.createElement('a');
      a.href = downloadUrl;
      const originalName = audioFile?.name.replace(/\.[^/.]+$/, "") || "karaoke";
      a.download = `${originalName}_готовый_микс.wav`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);

      setSuccessMessage('Песня успешно сведена и сохранена в качестве CD (WAV)! Ищите файл в загрузках.');
    } catch (err: any) {
      console.error(err);
      setErrorMessage(`Ошибка рендеринга микса: ${err.message || err}`);
    } finally {
      setIsExporting(false);
    }
  };

  // Форматирование времени (сс -> мм:сс)
  const formatTime = (time: number) => {
    const mins = Math.floor(time / 60);
    const secs = Math.floor(time % 60);
    return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
  };

  return (
    <div id="main-container" className="min-h-screen bg-[#050507] text-zinc-100 font-sans selection:bg-cyan-500 selection:text-black">
      {/* Шапка */}
      <header className="border-b border-white/[0.06] bg-white/[0.02] backdrop-blur-xl sticky top-0 z-40 px-6 py-4 shadow-[0_4px_30px_rgba(0,0,0,0.4)]">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-gradient-to-tr from-cyan-400 to-violet-600 rounded-xl shadow-lg shadow-cyan-500/20 flex items-center justify-center glow-cyan-active">
              <Disc className="w-6 h-6 text-black animate-spin" style={{ animationDuration: isPlaying ? '3s' : '15s' }} />
            </div>
            <div>
              <h1 className="text-xl font-extrabold tracking-tight bg-gradient-to-r from-white via-zinc-200 to-zinc-400 bg-clip-text text-transparent flex items-center gap-2">
                Сплиттер & Вокальная Студия <span className="text-xs bg-cyan-500/10 text-cyan-400 font-mono px-2 py-0.5 rounded-md border border-cyan-500/20 text-glow-cyan">AI-Core v1.0</span>
              </h1>
              <p className="text-xs text-zinc-400 font-medium">Мгновенное разделение на 4 дорожки, запись под минус и CD-экспорт микса</p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {audioFile && (
              <button 
                id="btn-reset-proj"
                onClick={handleResetProject}
                className="flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-rose-400 bg-white/[0.03] hover:bg-rose-500/10 border border-white/[0.08] hover:border-rose-500/20 rounded-lg transition-all duration-200"
              >
                <Trash2 className="w-3.5 h-3.5 text-rose-400" />
                Сбросить проект
              </button>
            )}
            <a 
              href="#instructions" 
              className="p-2 text-zinc-400 hover:text-cyan-400 hover:bg-white/[0.04] rounded-lg border border-transparent hover:border-white/[0.08] transition-all duration-200"
              title="Инструкция"
            >
              <HelpCircle className="w-5 h-5" />
            </a>
          </div>
        </div>
      </header>

      {/* Основной контент */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        
        {/* Информационные плашки */}
        <AnimatePresence>
          {errorMessage && (
            <motion.div 
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="p-4 bg-rose-950/25 border border-rose-500/20 rounded-xl flex items-start gap-3 shadow-[0_0_20px_rgba(244,63,94,0.08)]"
            >
              <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-bold text-rose-200">Произошла ошибка</p>
                <p className="text-xs text-rose-300/80 mt-1">{errorMessage}</p>
              </div>
            </motion.div>
          )}

          {successMessage && (
            <motion.div 
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="p-4 bg-emerald-950/20 border border-emerald-500/20 rounded-xl flex items-start gap-3 shadow-[0_0_20px_rgba(16,185,129,0.08)]"
            >
              <Check className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-bold text-emerald-200">Успешно</p>
                <p className="text-xs text-emerald-300/80 mt-1">{successMessage}</p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* ШАГ 1: ЗАГРУЗКА И ДЕКОДИРОВАНИЕ */}
        {!stems ? (
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-studio-card rounded-3xl p-10 sm:p-14 text-center max-w-2xl mx-auto space-y-6 shadow-2xl shadow-black/60 border-white/[0.08] hover:border-cyan-500/25 transition-all duration-300"
          >
            <div className="w-20 h-20 bg-cyan-500/10 text-cyan-400 rounded-2xl flex items-center justify-center mx-auto border border-cyan-500/20 shadow-[0_0_30px_rgba(6,182,212,0.15)] glow-cyan-active">
              {isDecoding ? (
                <RefreshCw className="w-9 h-9 animate-spin text-cyan-400" />
              ) : (
                <Upload className="w-9 h-9" />
              )}
            </div>

            <div className="space-y-2">
              <h3 className="text-xl font-extrabold text-white tracking-tight text-glow-cyan">
                {isDecoding ? 'Выполняется разложение трека...' : 'Загрузите вашу любимую песню'}
              </h3>
              <p className="text-sm text-zinc-400 max-w-md mx-auto leading-relaxed">
                {isDecoding 
                  ? 'Наша умная аудиосистема выполняет разложение и подавление звуковых частот в реальном времени.' 
                  : 'Выберите файл формата MP3, WAV, FLAC или AAC. Приложение мгновенно разделит его на вокал, ритм и инструменты.'}
              </p>
            </div>

            {isDecoding ? (
              <div className="space-y-4 max-w-md mx-auto">
                <div className="w-full bg-white/[0.05] h-2.5 rounded-full overflow-hidden border border-white/[0.05] p-[1px]">
                  <motion.div 
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-teal-400 to-indigo-500"
                    animate={{ width: ['0%', '100%'] }}
                    transition={{ duration: 7, repeat: Infinity, ease: "easeInOut" }}
                  />
                </div>
                <div className="flex items-center justify-center gap-2 text-xs font-mono text-cyan-400">
                  <Sparkles className="w-3.5 h-3.5 animate-pulse" />
                  <span>{decodingProgress}</span>
                </div>
              </div>
            ) : (
              <div className="pt-2">
                <label className="inline-flex items-center justify-center px-8 py-3.5 bg-gradient-to-r from-cyan-400 to-teal-500 hover:from-cyan-300 hover:to-teal-400 text-black font-extrabold text-sm rounded-xl cursor-pointer transition-all duration-200 shadow-lg shadow-cyan-500/10 hover:shadow-cyan-500/25 active:scale-[0.98]">
                  <span>Выбрать аудиофайл</span>
                  <input 
                    id="file-upload"
                    type="file" 
                    accept="audio/*" 
                    onChange={handleFileUpload} 
                    className="hidden" 
                  />
                </label>
                <div className="text-[10px] text-zinc-500 mt-4 font-mono">
                  Поддерживаются файлы до 30 МБ. Вся обработка происходит 100% локально в вашем браузере.
                </div>
              </div>
            )}
          </motion.div>
        ) : (
          /* РАБОЧАЯ СТУДИЯ ПРИ СКОМПИЛИРОВАННЫХ СТЕМАХ */
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
            
            {/* ЛЕВАЯ КОЛОНКА: СМЕШИВАНИЕ И ОПЦИИ ТРЕКА */}
            <div className="lg:col-span-8 space-y-6">
              
              {/* ВИЗУАЛИЗАТОР И ПЛЕЕР */}
              <div className="glass-studio-card rounded-2xl p-6 shadow-xl relative overflow-hidden shadow-black/40 hover:shadow-[0_0_30px_rgba(6,182,212,0.03)] transition-all duration-300">
                <div className="absolute top-0 left-0 w-[3px] bg-cyan-500 h-full shadow-[0_0_15px_rgba(6,182,212,0.8)]" />
                
                <div className="flex flex-col gap-5">
                  <div className="flex items-center justify-between">
                    <div>
                      <span className="text-[10px] uppercase font-bold tracking-widest text-cyan-400 font-mono text-glow-cyan">Активный проект</span>
                      <h2 className="text-base font-extrabold text-white truncate max-w-md flex items-center gap-2">
                        <Music className="w-4 h-4 text-cyan-400" />
                        {audioFile?.name}
                      </h2>
                    </div>
                    <div className="text-right">
                      <span className="text-xs font-mono text-cyan-400 bg-black/60 px-2.5 py-1 rounded-lg border border-white/[0.08] shadow-[0_0_10px_rgba(6,182,212,0.05)]">
                        {detectedBpm ? `${detectedBpm} BPM (Авто)` : 'Темп не определен'}
                      </span>
                    </div>
                  </div>

                  {/* Окно холста анализатора */}
                  <div className="relative h-28 bg-black/50 border border-white/[0.06] rounded-xl overflow-hidden shadow-inner">
                    <canvas 
                      ref={canvasRef} 
                      className="w-full h-full block" 
                      width={600} 
                      height={112}
                    />
                    <div className="absolute bottom-2 right-3 text-[10px] text-cyan-400 font-mono flex items-center gap-1.5 bg-black/80 backdrop-blur border border-white/[0.08] px-2 py-0.5 rounded-md">
                      <Activity className="w-3 h-3 text-cyan-400 animate-pulse" />
                      <span>LIVE ANALYZER</span>
                    </div>
                  </div>

                  {/* Таймлайн прокрутки */}
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-xs font-mono text-zinc-400">
                      <span className="text-cyan-400/80 font-semibold">{formatTime(currentTime)}</span>
                      <span>{formatTime(duration)}</span>
                    </div>
                    <input 
                      id="timeline-slider"
                      type="range" 
                      min={0} 
                      max={duration} 
                      step={0.1}
                      value={currentTime} 
                      onChange={handleSeek}
                      className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                    />
                  </div>

                  {/* ПУЛЬТ УПРАВЛЕНИЯ ПЛЕЕРОМ */}
                  <div className="flex flex-wrap items-center justify-between gap-4 pt-1 border-t border-white/[0.06]">
                    <div className="flex items-center gap-2.5">
                      <button 
                        id="btn-play-pause"
                        onClick={togglePlay}
                        className={`p-3 rounded-xl flex items-center justify-center transition-all duration-200 hover:scale-[1.04] active:scale-[0.96] ${
                          isPlaying 
                            ? 'bg-white/[0.08] text-cyan-400 border border-white/[0.1] hover:bg-white/[0.12] shadow-[0_0_15px_rgba(6,182,212,0.1)]' 
                            : 'bg-gradient-to-r from-cyan-400 to-sky-500 text-black hover:from-cyan-300 hover:to-sky-400 shadow-lg shadow-cyan-500/20 hover:shadow-cyan-500/35'
                        }`}
                        title={isPlaying ? "Пауза" : "Играть"}
                      >
                        {isPlaying ? <Pause className="w-5 h-5 fill-current" /> : <Play className="w-5 h-5 fill-current" />}
                      </button>
                      
                      <button 
                        id="btn-reset-time"
                        onClick={handleReset}
                        className="p-3 bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] hover:border-white/[0.15] rounded-xl text-zinc-300 transition-all duration-200 active:scale-[0.95]"
                        title="В начало"
                      >
                        <RotateCcw className="w-5 h-5" />
                      </button>
                    </div>

                    {/* Выбор скорости */}
                    <div className="flex items-center gap-2 bg-black/40 p-1.5 rounded-xl border border-white/[0.06]">
                      <span className="text-[10px] font-mono text-zinc-500 uppercase font-bold pl-1.5 pr-1">Скорость:</span>
                      {[0.75, 1.0, 1.25, 1.5].map((rate) => (
                        <button
                          key={rate}
                          id={`btn-speed-${rate}`}
                          onClick={() => handlePlaybackRateChange(rate)}
                          className={`px-2 py-1 text-xs font-mono font-bold rounded-lg transition-all duration-150 ${
                            playbackRate === rate 
                              ? 'bg-gradient-to-r from-cyan-400 to-sky-500 text-black shadow-md shadow-cyan-500/10' 
                              : 'text-zinc-400 hover:text-white hover:bg-white/[0.05]'
                          }`}
                        >
                          {rate}x
                        </button>
                      ))}
                    </div>

                    {/* Общая мастер-громкость */}
                    <div className="flex items-center gap-2 bg-black/40 p-2 rounded-xl border border-white/[0.06]">
                      <Volume2 className="w-4 h-4 text-cyan-400" />
                      <input 
                        id="master-volume-slider"
                        type="range" 
                        min={0} 
                        max={100} 
                        value={masterVolume}
                        onChange={(e) => setMasterVolume(parseInt(e.target.value))}
                        className="w-20 h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                        title={`Громкость мастера: ${masterVolume}%`}
                      />
                      <span className="text-xs font-mono text-cyan-400 w-8 text-right font-bold">{masterVolume}%</span>
                    </div>
                  </div>

                </div>
              </div>

              {/* ПУЛЬТ СТЕМ-МИКШЕРА (4 ДОРОЖКИ) */}
              <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-6 border-white/[0.08] shadow-black/40">
                <div className="flex items-center justify-between border-b border-white/[0.06] pb-4 flex-wrap gap-2">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-5 h-5 text-cyan-400" />
                    <div>
                      <h3 className="font-extrabold text-white">4-Дорожечный Сплиттер</h3>
                      <p className="text-xs text-zinc-400">Управляйте балансом вокала, бита и мелодии</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    {(soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && (
                      <button
                        id="btn-clear-all-solos"
                        onClick={() => setSoloStems({ vocals: false, backing: false, drums: false, instruments: false })}
                        className="text-[10px] bg-amber-500/15 hover:bg-amber-500/30 text-amber-400 border border-amber-500/40 px-2.5 py-1 rounded-lg flex items-center gap-1.5 font-extrabold transition-all duration-150 active:scale-[0.95] shadow-[0_0_15px_rgba(245,158,11,0.1)] hover:shadow-[0_0_20px_rgba(245,158,11,0.2)] animate-pulse cursor-pointer"
                        title="Сбросить все соло и играть все дорожки вместе"
                      >
                        ❌ Снять все Solo
                      </button>
                    )}
                    <div className="text-xs text-cyan-400 font-bold font-mono bg-cyan-500/10 px-3 py-1 rounded-lg border border-cyan-500/20 text-glow-cyan">
                      DSP MIXING LIVE
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  
                  {/* ДОРОЖКА 1: ВОКАЛ */}
                  <div className={`p-4 rounded-xl border transition-all duration-300 ${
                    soloStems.vocals ? 'border-amber-500/60 bg-amber-500/[0.04] shadow-[0_0_20px_rgba(245,158,11,0.08)]' : 
                    (soloStems.backing || soloStems.drums || soloStems.instruments) ? 'border-white/[0.02] bg-white/[0.01] opacity-40' :
                    mutedStems.vocals ? 'border-white/[0.02] bg-white/[0.01] opacity-40' : 'border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.04]'
                  }`}>
                    <div className="flex items-center justify-between mb-3">
                      <div className="flex items-center gap-2">
                        <div className="p-2 bg-cyan-500/10 text-cyan-400 rounded-lg">
                          <Mic className="w-4 h-4" />
                        </div>
                        <div>
                          <span className="text-xs font-bold text-white block">1. Голос / Вокал</span>
                          <span className="text-[10px] text-zinc-500 font-mono">300Hz - 3.2kHz</span>
                        </div>
                      </div>
                      <div className="flex gap-1">
                        <button 
                          id="btn-solo-vocals"
                          onClick={() => setSoloStems(prev => ({ ...prev, vocals: !prev.vocals }))}
                          className={`px-2 py-0.5 text-[9px] font-bold font-mono rounded-md border transition-all duration-150 ${
                            soloStems.vocals ? 'bg-amber-500 text-black border-amber-500 font-black shadow-[0_0_10px_rgba(245,158,11,0.3)]' : 'text-zinc-500 border-white/[0.08] hover:border-white/[0.2] hover:text-white'
                          }`}
                        >
                          SOLO
                        </button>
                        <button 
                          id="btn-mute-vocals"
                          onClick={() => setMutedStems(prev => ({ ...prev, vocals: !prev.vocals }))}
                          className={`p-1.5 rounded-md border transition-all duration-150 ${
                            mutedStems.vocals ? 'bg-rose-500 text-black border-rose-500' : 'text-zinc-500 border-white/[0.08] hover:border-rose-500/40 hover:text-rose-400'
                          }`}
                        >
                          <VolumeX className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <input 
                        id="slider-vol-vocals"
                        type="range" 
                        min={0} 
                        max={120} 
                        value={volVocals} 
                        disabled={mutedStems.vocals || ((soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && !soloStems.vocals)}
                        onChange={(e) => setVolVocals(parseInt(e.target.value))}
                        className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                      />
                      <span className="text-xs font-mono text-cyan-400 font-bold w-10 text-right">{volVocals}%</span>
                    </div>
                  </div>

                  {/* ДОРОЖКА 2: МИНУСОВКА */}
                  <div className={`p-4 rounded-xl border transition-all duration-300 ${
                    soloStems.backing ? 'border-amber-500/60 bg-amber-500/[0.04] shadow-[0_0_20px_rgba(245,158,11,0.08)]' : 
                    (soloStems.vocals || soloStems.drums || soloStems.instruments) ? 'border-white/[0.02] bg-white/[0.01] opacity-40' :
                    mutedStems.backing ? 'border-white/[0.02] bg-white/[0.01] opacity-40' : 'border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.04]'
                  }`}>
                    <div className="flex items-center justify-between mb-3">
                      <div className="flex items-center gap-2">
                        <div className="p-2 bg-indigo-500/10 text-indigo-400 rounded-lg">
                          <Music4 className="w-4 h-4" />
                        </div>
                        <div>
                          <span className="text-xs font-bold text-white block">2. Минусовка (Center Cut)</span>
                          <span className="text-[10px] text-zinc-500 font-mono">Left - Right Stereo Diff</span>
                        </div>
                      </div>
                      <div className="flex gap-1">
                        <button 
                          id="btn-solo-backing"
                          onClick={() => setSoloStems(prev => ({ ...prev, backing: !prev.backing }))}
                          className={`px-2 py-0.5 text-[9px] font-bold font-mono rounded-md border transition-all duration-150 ${
                            soloStems.backing ? 'bg-amber-500 text-black border-amber-500 font-black shadow-[0_0_10px_rgba(245,158,11,0.3)]' : 'text-zinc-500 border-white/[0.08] hover:border-white/[0.2] hover:text-white'
                          }`}
                        >
                          SOLO
                        </button>
                        <button 
                          id="btn-mute-backing"
                          onClick={() => setMutedStems(prev => ({ ...prev, backing: !prev.backing }))}
                          className={`p-1.5 rounded-md border transition-all duration-150 ${
                            mutedStems.backing ? 'bg-rose-500 text-black border-rose-500' : 'text-zinc-500 border-white/[0.08] hover:border-rose-500/40 hover:text-rose-400'
                          }`}
                        >
                          <VolumeX className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <input 
                        id="slider-vol-backing"
                        type="range" 
                        min={0} 
                        max={120} 
                        value={volBacking} 
                        disabled={mutedStems.backing || ((soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && !soloStems.backing)}
                        onChange={(e) => setVolBacking(parseInt(e.target.value))}
                        className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-indigo-400 outline-none hover:bg-white/[0.1] transition-colors"
                      />
                      <span className="text-xs font-mono text-indigo-400 font-bold w-10 text-right">{volBacking}%</span>
                    </div>
                  </div>

                  {/* ДОРОЖКА 3: УДАРНЫЕ */}
                  <div className={`p-4 rounded-xl border transition-all duration-300 ${
                    soloStems.drums ? 'border-amber-500/60 bg-amber-500/[0.04] shadow-[0_0_20px_rgba(245,158,11,0.08)]' : 
                    (soloStems.vocals || soloStems.backing || soloStems.instruments) ? 'border-white/[0.02] bg-white/[0.01] opacity-40' :
                    mutedStems.drums ? 'border-white/[0.02] bg-white/[0.01] opacity-40' : 'border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.04]'
                  }`}>
                    <div className="flex items-center justify-between mb-3">
                      <div className="flex items-center gap-2">
                        <div className="p-2 bg-emerald-500/10 text-emerald-400 rounded-lg">
                          <Flame className="w-4 h-4" />
                        </div>
                        <div>
                          <span className="text-xs font-bold text-white block">3. Бас & Ударные</span>
                          <span className="text-[10px] text-zinc-500 font-mono">Lowpass &lt;110Hz + Highs</span>
                        </div>
                      </div>
                      <div className="flex gap-1">
                        <button 
                          id="btn-solo-drums"
                          onClick={() => setSoloStems(prev => ({ ...prev, drums: !prev.drums }))}
                          className={`px-2 py-0.5 text-[9px] font-bold font-mono rounded-md border transition-all duration-150 ${
                            soloStems.drums ? 'bg-amber-500 text-black border-amber-500 font-black shadow-[0_0_10px_rgba(245,158,11,0.3)]' : 'text-zinc-500 border-white/[0.08] hover:border-white/[0.2] hover:text-white'
                          }`}
                        >
                          SOLO
                        </button>
                        <button 
                          id="btn-mute-drums"
                          onClick={() => setMutedStems(prev => ({ ...prev, drums: !prev.drums }))}
                          className={`p-1.5 rounded-md border transition-all duration-150 ${
                            mutedStems.drums ? 'bg-rose-500 text-black border-rose-500' : 'text-zinc-500 border-white/[0.08] hover:border-rose-500/40 hover:text-rose-400'
                          }`}
                        >
                          <VolumeX className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <input 
                        id="slider-vol-drums"
                        type="range" 
                        min={0} 
                        max={120} 
                        value={volDrums} 
                        disabled={mutedStems.drums || ((soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && !soloStems.drums)}
                        onChange={(e) => setVolDrums(parseInt(e.target.value))}
                        className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-emerald-400 outline-none hover:bg-white/[0.1] transition-colors"
                      />
                      <span className="text-xs font-mono text-emerald-400 font-bold w-10 text-right">{volDrums}%</span>
                    </div>
                  </div>

                  {/* ДОРОЖКА 4: ИНСТРУМЕНТЫ */}
                  <div className={`p-4 rounded-xl border transition-all duration-300 ${
                    soloStems.instruments ? 'border-amber-500/60 bg-amber-500/[0.04] shadow-[0_0_20px_rgba(245,158,11,0.08)]' : 
                    (soloStems.vocals || soloStems.backing || soloStems.drums) ? 'border-white/[0.02] bg-white/[0.01] opacity-40' :
                    mutedStems.instruments ? 'border-white/[0.02] bg-white/[0.01] opacity-40' : 'border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.04]'
                  }`}>
                    <div className="flex items-center justify-between mb-3">
                      <div className="flex items-center gap-2">
                        <div className="p-2 bg-purple-500/10 text-purple-400 rounded-lg">
                          <Sliders className="w-4 h-4" />
                        </div>
                        <div>
                          <span className="text-xs font-bold text-white block">4. Гармония / Мелодия</span>
                          <span className="text-[10px] text-zinc-500 font-mono">Highpass &gt;180Hz</span>
                        </div>
                      </div>
                      <div className="flex gap-1">
                        <button 
                          id="btn-solo-instruments"
                          onClick={() => setSoloStems(prev => ({ ...prev, instruments: !prev.instruments }))}
                          className={`px-2 py-0.5 text-[9px] font-bold font-mono rounded-md border transition-all duration-150 ${
                            soloStems.instruments ? 'bg-amber-500 text-black border-amber-500 font-black shadow-[0_0_10px_rgba(245,158,11,0.3)]' : 'text-zinc-500 border-white/[0.08] hover:border-white/[0.2] hover:text-white'
                          }`}
                        >
                          SOLO
                        </button>
                        <button 
                          id="btn-mute-instruments"
                          onClick={() => setMutedStems(prev => ({ ...prev, instruments: !prev.instruments }))}
                          className={`p-1.5 rounded-md border transition-all duration-150 ${
                            mutedStems.instruments ? 'bg-rose-500 text-black border-rose-500' : 'text-zinc-500 border-white/[0.08] hover:border-rose-500/40 hover:text-rose-400'
                          }`}
                        >
                          <VolumeX className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <input 
                        id="slider-vol-instruments"
                        type="range" 
                        min={0} 
                        max={120} 
                        value={volInstruments} 
                        disabled={mutedStems.instruments || ((soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && !soloStems.instruments)}
                        onChange={(e) => setVolInstruments(parseInt(e.target.value))}
                        className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-purple-400 outline-none hover:bg-white/[0.1] transition-colors"
                      />
                      <span className="text-xs font-mono text-purple-400 font-bold w-10 text-right">{volInstruments}%</span>
                    </div>
                  </div>

                </div>

                {/* БЫСТРЫЕ ШАБЛОНЫ МИКСИРОВАНИЯ */}
                <div className="pt-2 flex flex-wrap items-center gap-2">
                  <span className="text-xs text-zinc-400 mr-2 font-bold font-mono">БЫСТРЫЕ ПРЕСЕТЫ:</span>
                  <button 
                    id="btn-preset-karaoke"
                    onClick={() => {
                      setVolVocals(0); setVolBacking(100); setVolDrums(100); setVolInstruments(100);
                      setSoloStems({ vocals: false, backing: false, drums: false, instruments: false });
                      setMutedStems({ vocals: false, backing: false, drums: false, instruments: false });
                    }}
                    className="px-3.5 py-1.5 bg-cyan-500/5 hover:bg-cyan-500/15 border border-cyan-500/20 hover:border-cyan-500/40 text-xs font-bold rounded-lg text-cyan-400 transition-all duration-200"
                  >
                    🎤 Чистая минусовка (Без голоса)
                  </button>
                  <button 
                    id="btn-preset-acapella"
                    onClick={() => {
                      setVolVocals(120); setVolBacking(0); setVolDrums(0); setVolInstruments(0);
                      setSoloStems({ vocals: true, backing: false, drums: false, instruments: false });
                    }}
                    className="px-3.5 py-1.5 bg-amber-500/5 hover:bg-amber-500/15 border border-amber-500/20 hover:border-amber-500/40 text-xs font-bold rounded-lg text-amber-400 transition-all duration-200"
                  >
                    🗣️ Только вокал (Акапелла)
                  </button>
                  <button 
                    id="btn-preset-groove"
                    onClick={() => {
                      setVolVocals(0); setVolBacking(0); setVolDrums(110); setVolInstruments(0);
                      setSoloStems({ vocals: false, backing: false, drums: true, instruments: false });
                    }}
                    className="px-3.5 py-1.5 bg-emerald-500/5 hover:bg-emerald-500/15 border border-emerald-500/20 hover:border-emerald-500/40 text-xs font-bold rounded-lg text-emerald-400 transition-all duration-200"
                  >
                    🥁 Только ритм и ударные
                  </button>
                  <button 
                    id="btn-preset-original"
                    onClick={() => {
                      setVolVocals(100); setVolBacking(100); setVolDrums(100); setVolInstruments(100);
                      setSoloStems({ vocals: false, backing: false, drums: false, instruments: false });
                      setMutedStems({ vocals: false, backing: false, drums: false, instruments: false });
                    }}
                    className="px-3.5 py-1.5 bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] hover:border-white/[0.15] text-xs font-bold rounded-lg text-zinc-300 transition-all duration-200"
                  >
                    📻 Оригинальный микс
                  </button>
                  {(soloStems.vocals || soloStems.backing || soloStems.drums || soloStems.instruments) && (
                    <button 
                      id="btn-preset-reset-solos"
                      onClick={() => {
                        setSoloStems({ vocals: false, backing: false, drums: false, instruments: false });
                      }}
                      className="px-3.5 py-1.5 bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/30 hover:border-rose-500/50 text-xs font-bold rounded-lg text-rose-400 transition-all duration-200 animate-pulse cursor-pointer"
                    >
                      ❌ Удалить Solo (Сбросить)
                    </button>
                  )}
                </div>
              </div>

              {/* СТУДИЙНАЯ НАРЕЗКА И ТАЙМЛАЙН */}
              {stems && (
                <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-5 border-white/[0.08] shadow-black/40 hover:shadow-[0_0_30px_rgba(6,182,212,0.03)] transition-all duration-300">
                  <div className="flex items-center gap-2 border-b border-white/[0.06] pb-3">
                    <Sliders className="w-5 h-5 text-cyan-400 animate-pulse text-glow-cyan" />
                    <div>
                      <h3 className="font-extrabold text-white flex items-center gap-1.5">
                        ✂️ Интеллектуальный Редактор Дорожек
                        <span className="text-[10px] bg-cyan-500/10 text-cyan-400 font-mono px-1.5 py-0.5 rounded border border-cyan-500/20">NEW</span>
                      </h3>
                      <p className="text-xs text-zinc-400">Выберите, где именно оставить инструмент, а где — удалить его</p>
                    </div>
                  </div>

                  {/* Переключатель дорожек (Tabs) */}
                  <div className="grid grid-cols-4 gap-1 p-1 bg-black/40 rounded-xl border border-white/[0.04]">
                    {(['vocals', 'backing', 'drums', 'instruments'] as const).map((key) => {
                      const isActive = activeEditingStem === key;
                      const label = 
                        key === 'vocals' ? 'Вокал' : 
                        key === 'backing' ? 'Минус' : 
                        key === 'drums' ? 'Ритм' : 'Мелодия';
                      const colorClass = 
                        key === 'vocals' ? 'text-cyan-400' : 
                        key === 'backing' ? 'text-indigo-400' : 
                        key === 'drums' ? 'text-emerald-400' : 'text-purple-400';
                      
                      return (
                        <button
                          key={key}
                          onClick={() => setActiveEditingStem(key)}
                          className={`py-2 text-[11px] font-bold rounded-lg transition-all duration-200 flex flex-col items-center justify-center gap-1 ${
                            isActive 
                              ? 'bg-white/[0.06] text-white shadow-md border border-white/[0.08]' 
                              : 'text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.02] border border-transparent'
                          }`}
                        >
                          <span className={`${colorClass} font-black`}>{label}</span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Настройки выбранной дорожки */}
                  <div className="space-y-4">
                    <div className="space-y-2">
                      <label className="text-xs font-bold text-zinc-300">Режим воспроизведения инструмента:</label>
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                        <button
                          onClick={() => handleSetFilterMode(activeEditingStem, 'always')}
                          className={`p-2.5 text-xs font-bold rounded-xl border text-center transition-all duration-150 flex flex-col justify-center items-center gap-1 ${
                            stemFilters[activeEditingStem].mode === 'always'
                              ? 'bg-cyan-500/10 text-cyan-400 border-cyan-500/40 shadow-[0_0_15px_rgba(6,182,212,0.05)]'
                              : 'bg-white/[0.01] text-zinc-400 border-white/[0.06] hover:bg-white/[0.03] hover:text-zinc-200'
                          }`}
                        >
                          <span className="text-base">🟢</span>
                          <span>Играть всегда</span>
                        </button>
                        <button
                          onClick={() => handleSetFilterMode(activeEditingStem, 'only_ranges')}
                          className={`p-2.5 text-xs font-bold rounded-xl border text-center transition-all duration-150 flex flex-col justify-center items-center gap-1 ${
                            stemFilters[activeEditingStem].mode === 'only_ranges'
                              ? 'bg-blue-500/10 text-blue-400 border-blue-500/40 shadow-[0_0_15px_rgba(59,130,246,0.05)]'
                              : 'bg-white/[0.01] text-zinc-400 border-white/[0.06] hover:bg-white/[0.03] hover:text-zinc-200'
                          }`}
                        >
                          <span className="text-base">🔵</span>
                          <span>Оставить только тут</span>
                        </button>
                        <button
                          onClick={() => handleSetFilterMode(activeEditingStem, 'mute_ranges')}
                          className={`p-2.5 text-xs font-bold rounded-xl border text-center transition-all duration-150 flex flex-col justify-center items-center gap-1 ${
                            stemFilters[activeEditingStem].mode === 'mute_ranges'
                              ? 'bg-rose-500/10 text-rose-400 border-rose-500/40 shadow-[0_0_15px_rgba(244,63,94,0.05)]'
                              : 'bg-white/[0.01] text-zinc-400 border-white/[0.06] hover:bg-white/[0.03] hover:text-zinc-200'
                          }`}
                        >
                          <span className="text-base">🔴</span>
                          <span>Удалить (вырезать) тут</span>
                        </button>
                      </div>
                    </div>

                    {/* Список интервалов */}
                    {stemFilters[activeEditingStem].mode !== 'always' && (
                      <div className="space-y-3.5 pt-2 border-t border-white/[0.04]">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-zinc-400">
                            Временные отрезки ({stemFilters[activeEditingStem].intervals.length}):
                          </span>
                          <button
                            onClick={() => handleAddInterval(activeEditingStem)}
                            className="px-3 py-1.5 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-400 border border-cyan-500/25 hover:border-cyan-500/45 text-[11px] font-bold rounded-lg transition-all duration-150 flex items-center gap-1 active:scale-[0.98]"
                          >
                            <Plus className="w-3.5 h-3.5" /> Добавить отрезок
                          </button>
                        </div>

                        {stemFilters[activeEditingStem].intervals.length === 0 ? (
                          <div className="text-center p-6 bg-black/30 border border-dashed border-white/[0.06] rounded-xl">
                            <Sliders className="w-8 h-8 text-zinc-600 mx-auto mb-2 animate-pulse" />
                            <p className="text-xs text-zinc-400 font-medium">Интервалы не добавлены.</p>
                            <p className="text-[10px] text-zinc-500 mt-1 font-sans">Инструмент играет на протяжении всей песни. Нажмите кнопку выше, чтобы вырезать или оставить определенные фрагменты.</p>
                          </div>
                        ) : (
                          <div className="space-y-3 max-h-[300px] overflow-y-auto pr-1">
                            {stemFilters[activeEditingStem].intervals.map((inv, idx) => (
                              <div 
                                key={inv.id} 
                                className="p-3.5 bg-black/40 border border-white/[0.06] rounded-xl space-y-3 shadow-inner relative hover:border-white/[0.12] transition-colors"
                              >
                                <div className="flex items-center justify-between">
                                  <span className="text-[10px] uppercase font-bold text-zinc-500 font-mono">
                                    Отрезок #{idx + 1}
                                  </span>
                                  <button
                                    onClick={() => handleRemoveInterval(activeEditingStem, inv.id)}
                                    className="p-1.5 text-zinc-500 hover:text-rose-400 hover:bg-white/[0.04] border border-transparent hover:border-white/[0.08] rounded transition-all duration-150"
                                    title="Удалить этот отрезок"
                                  >
                                    <Trash2 className="w-3.5 h-3.5" />
                                  </button>
                                </div>

                                {/* Слайдеры времени */}
                                <div className="space-y-2.5">
                                  {/* Время начала */}
                                  <div className="space-y-1">
                                    <div className="flex items-center justify-between text-xs text-zinc-400 font-mono">
                                      <span className="font-semibold text-[11px]">Начало (Start):</span>
                                      <div className="flex items-center gap-2">
                                        <button 
                                          onClick={() => handleUpdateIntervalTime(activeEditingStem, inv.id, 'start', Math.floor(currentTime))}
                                          className="px-1.5 py-0.5 bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[9px] rounded font-sans text-cyan-400 cursor-pointer"
                                          title="Поставить текущее время плеера"
                                        >
                                          ⏱️ Поставить сейчас ({formatTime(currentTime)})
                                        </button>
                                        <span className="text-cyan-400 font-bold text-xs">{formatTime(inv.start)} ({inv.start} сек)</span>
                                      </div>
                                    </div>
                                    <input 
                                      type="range"
                                      min={0}
                                      max={Math.floor(duration || 120)}
                                      value={inv.start}
                                      onChange={(e) => handleUpdateIntervalTime(activeEditingStem, inv.id, 'start', parseInt(e.target.value))}
                                      className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1]"
                                    />
                                  </div>

                                  {/* Время окончания */}
                                  <div className="space-y-1">
                                    <div className="flex items-center justify-between text-xs text-zinc-400 font-mono">
                                      <span className="font-semibold text-[11px]">Конец (End):</span>
                                      <div className="flex items-center gap-2">
                                        <button 
                                          onClick={() => handleUpdateIntervalTime(activeEditingStem, inv.id, 'end', Math.floor(currentTime))}
                                          className="px-1.5 py-0.5 bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[9px] rounded font-sans text-indigo-400 cursor-pointer"
                                          title="Поставить текущее время плеера"
                                        >
                                          ⏱️ Поставить сейчас ({formatTime(currentTime)})
                                        </button>
                                        <span className="text-indigo-400 font-bold text-xs">{formatTime(inv.end)} ({inv.end} сек)</span>
                                      </div>
                                    </div>
                                    <input 
                                      type="range"
                                      min={0}
                                      max={Math.floor(duration || 120)}
                                      value={inv.end}
                                      onChange={(e) => handleUpdateIntervalTime(activeEditingStem, inv.id, 'end', parseInt(e.target.value))}
                                      className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-indigo-400 outline-none hover:bg-white/[0.1]"
                                    />
                                  </div>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* 🗺️ СТРУКТУРА И СЕКЦИИ ПЕСНИ (АРАНЖИРОВЩИК) */}
              {stems && (
                <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-5 border-white/[0.08] shadow-black/40 hover:shadow-[0_0_30px_rgba(168,85,247,0.03)] transition-all duration-300">
                  <div className="flex items-center justify-between border-b border-white/[0.06] pb-3 flex-wrap gap-2">
                    <div className="flex items-center gap-2">
                      <Layers className="w-5 h-5 text-purple-400 animate-pulse text-glow-purple" />
                      <div>
                        <h3 className="font-extrabold text-white flex items-center gap-1.5">
                          🗺️ Конструктор Секций Песни
                          <span className="text-[10px] bg-purple-500/10 text-purple-400 font-mono px-1.5 py-0.5 rounded border border-purple-500/20">ARRANGER</span>
                        </h3>
                        <p className="text-xs text-zinc-400">Разделите песню на части и аранжируйте инструменты</p>
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-2 justify-between items-center">
                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={handleAddSection}
                        className="px-3 py-1.5 bg-purple-500/10 hover:bg-purple-500/20 text-purple-400 border border-purple-500/20 hover:border-purple-500/40 text-xs font-bold rounded-lg transition-all duration-200 flex items-center gap-1.5 active:scale-[0.98] cursor-pointer"
                      >
                        <Plus className="w-3.5 h-3.5" /> Добавить секцию
                      </button>
                      <button
                        onClick={handleAutoGenerateSections}
                        className="px-3 py-1.5 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-400 border border-cyan-500/20 hover:border-cyan-500/40 text-xs font-bold rounded-lg transition-all duration-200 flex items-center gap-1.5 active:scale-[0.98] cursor-pointer"
                        title="Автоматически создаст 4 классические секции: Вступление, Куплет, Припев и Финал"
                      >
                        ⚡ Авто-разбивка на 4 части
                      </button>
                    </div>

                    {songSections.length > 0 && (
                      <button
                        onClick={handleClearAllSections}
                        className="px-2.5 py-1.5 text-[11px] text-zinc-500 hover:text-rose-400 hover:bg-rose-500/10 border border-transparent hover:border-rose-500/20 rounded-lg transition-all duration-150 cursor-pointer"
                      >
                        Удалить все ({songSections.length})
                      </button>
                    )}
                  </div>

                  {songSections.length === 0 ? (
                    <div className="text-center p-6 bg-black/30 border border-dashed border-white/[0.06] rounded-xl">
                      <Layers className="w-8 h-8 text-zinc-600 mx-auto mb-2 animate-pulse" />
                      <p className="text-xs text-zinc-400 font-medium">Секции аранжировки не созданы.</p>
                      <p className="text-[10px] text-zinc-500 mt-1 font-sans leading-relaxed">
                        Нажмите кнопки выше, чтобы разделить песню на отдельные части (например, убрать вокал во вступлении и оставить только бас в припеве).
                      </p>
                    </div>
                  ) : (
                    <div className="space-y-3 max-h-[400px] overflow-y-auto pr-1">
                      {songSections.map((sec, idx) => (
                        <div 
                          key={sec.id} 
                          className="p-3.5 bg-black/40 border border-white/[0.06] rounded-xl space-y-3 shadow-inner relative hover:border-white/[0.12] transition-colors"
                        >
                          {/* Шапка Секции */}
                          <div className="flex items-center justify-between gap-2">
                            <input
                              type="text"
                              value={sec.name}
                              onChange={(e) => handleUpdateSectionField(sec.id, 'name', e.target.value)}
                              className="bg-transparent border-b border-transparent hover:border-white/[0.12] focus:border-purple-500/50 text-xs font-bold text-white focus:outline-none py-0.5 px-1 rounded transition-colors w-1/2"
                              title="Нажмите, чтобы переименовать секцию"
                            />
                            <div className="flex items-center gap-1.5">
                              <span className="text-[9px] bg-white/[0.04] px-1.5 py-0.5 rounded text-zinc-400 font-mono">
                                Секция {idx + 1}
                              </span>
                              <button
                                onClick={() => handleRemoveSection(sec.id)}
                                className="p-1.5 text-zinc-500 hover:text-rose-400 hover:bg-white/[0.04] border border-transparent hover:border-white/[0.08] rounded transition-all duration-150 cursor-pointer"
                                title="Удалить секцию"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </div>

                          {/* Временные интервалы */}
                          <div className="grid grid-cols-2 gap-3.5">
                            <div className="space-y-1">
                              <div className="flex justify-between text-[10px] text-zinc-400 font-mono">
                                <span>Начало:</span>
                                <div className="flex items-center gap-1">
                                  <button
                                    onClick={() => handleUpdateSectionField(sec.id, 'start', Math.floor(currentTime))}
                                    className="px-1 py-0.2 bg-white/[0.03] hover:bg-white/[0.08] text-[8px] rounded border border-white/[0.08] text-cyan-400"
                                    title="Поставить текущее время"
                                  >
                                    ⏱️
                                  </button>
                                  <span className="text-cyan-400 font-bold">{formatTime(sec.start)}</span>
                                </div>
                              </div>
                              <input 
                                type="range" 
                                min={0} 
                                max={Math.floor(duration || 120)} 
                                value={sec.start} 
                                onChange={(e) => handleUpdateSectionField(sec.id, 'start', parseInt(e.target.value))}
                                className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none"
                              />
                            </div>

                            <div className="space-y-1">
                              <div className="flex justify-between text-[10px] text-zinc-400 font-mono">
                                <span>Конец:</span>
                                <div className="flex items-center gap-1">
                                  <button
                                    onClick={() => handleUpdateSectionField(sec.id, 'end', Math.floor(currentTime))}
                                    className="px-1 py-0.2 bg-white/[0.03] hover:bg-white/[0.08] text-[8px] rounded border border-white/[0.08] text-indigo-400"
                                    title="Поставить текущее время"
                                  >
                                    ⏱️
                                  </button>
                                  <span className="text-indigo-400 font-bold">{formatTime(sec.end)}</span>
                                </div>
                              </div>
                              <input 
                                type="range" 
                                min={0} 
                                max={Math.floor(duration || 120)} 
                                value={sec.end} 
                                onChange={(e) => handleUpdateSectionField(sec.id, 'end', parseInt(e.target.value))}
                                className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-indigo-400 outline-none"
                              />
                            </div>
                          </div>

                          {/* Выбор Инструментов для этой Секции */}
                          <div className="pt-2 border-t border-white/[0.04] flex items-center justify-between flex-wrap gap-2">
                            <span className="text-[10px] uppercase font-bold text-zinc-500 font-mono">
                              ИГРАЮТ В ЭТОЙ ЧАСТИ:
                            </span>

                            <div className="flex gap-1.5">
                              {/* Вокал */}
                              <button
                                onClick={() => handleUpdateSectionField(sec.id, 'vocals', !sec.vocals)}
                                className={`w-8 h-8 rounded-lg border flex items-center justify-center transition-all duration-200 cursor-pointer ${
                                  sec.vocals 
                                    ? 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30 shadow-[0_0_10px_rgba(6,182,212,0.15)] font-black' 
                                    : 'text-zinc-600 border-white/[0.04] bg-white/[0.01] hover:text-zinc-400'
                                }`}
                                title={sec.vocals ? 'Вокал включен в этой секции' : 'Вокал отключен в этой секции'}
                              >
                                <Mic className="w-3.5 h-3.5" />
                              </button>

                              {/* Минус */}
                              <button
                                onClick={() => handleUpdateSectionField(sec.id, 'backing', !sec.backing)}
                                className={`w-8 h-8 rounded-lg border flex items-center justify-center transition-all duration-200 cursor-pointer ${
                                  sec.backing 
                                    ? 'bg-indigo-500/10 text-indigo-400 border-indigo-500/30 shadow-[0_0_10px_rgba(99,102,241,0.15)] font-black' 
                                    : 'text-zinc-600 border-white/[0.04] bg-white/[0.01] hover:text-zinc-400'
                                }`}
                                title={sec.backing ? 'Минусовка включена' : 'Минусовка отключена'}
                              >
                                <Music4 className="w-3.5 h-3.5" />
                              </button>

                              {/* Ритм */}
                              <button
                                onClick={() => handleUpdateSectionField(sec.id, 'drums', !sec.drums)}
                                className={`w-8 h-8 rounded-lg border flex items-center justify-center transition-all duration-200 cursor-pointer ${
                                  sec.drums 
                                    ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30 shadow-[0_0_10px_rgba(16,185,129,0.15)] font-black' 
                                    : 'text-zinc-600 border-white/[0.04] bg-white/[0.01] hover:text-zinc-400'
                                }`}
                                title={sec.drums ? 'Бас и ударные включены' : 'Бас и ударные отключены'}
                              >
                                <Flame className="w-3.5 h-3.5" />
                              </button>

                              {/* Инструменты */}
                              <button
                                onClick={() => handleUpdateSectionField(sec.id, 'instruments', !sec.instruments)}
                                className={`w-8 h-8 rounded-lg border flex items-center justify-center transition-all duration-200 cursor-pointer ${
                                  sec.instruments 
                                    ? 'bg-purple-500/10 text-purple-400 border-purple-500/30 shadow-[0_0_10px_rgba(168,85,247,0.15)] font-black' 
                                    : 'text-zinc-600 border-white/[0.04] bg-white/[0.01] hover:text-zinc-400'
                                }`}
                                title={sec.instruments ? 'Мелодические инструменты включены' : 'Мелодические инструменты отключены'}
                              >
                                <Sliders className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

            </div>

            {/* ПРАВАЯ КОЛОНКА: ЗАПИСЬ МИКРОФОНА, ЭФФЕКТЫ И ЭКСПОРТ */}
            <div className="lg:col-span-4 space-y-6">
              
              {/* ЗАПИСЬ С МИКРОФОНА */}
              <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-5 border-white/[0.08] shadow-black/40 hover:shadow-[0_0_30px_rgba(244,63,94,0.03)] transition-all duration-300">
                <div className="flex items-center gap-2 border-b border-white/[0.06] pb-3">
                  <Mic className="w-5 h-5 text-rose-400 animate-pulse text-glow-rose" />
                  <div>
                    <h3 className="font-extrabold text-white">Запись своего голоса</h3>
                    <p className="text-xs text-zinc-400">Спойте поверх вашей минусовки</p>
                  </div>
                </div>

                {isRecording ? (
                  <div className="p-5 bg-rose-500/[0.03] border border-rose-500/35 rounded-xl text-center space-y-4 shadow-[0_0_20px_rgba(244,63,94,0.06)] glow-rose-active">
                    <div className="flex items-center justify-center gap-2">
                      <span className="w-2.5 h-2.5 bg-rose-500 rounded-full animate-ping" />
                      <span className="text-xs font-extrabold text-rose-400 font-mono tracking-widest text-glow-rose">RECORDING LIVE</span>
                    </div>
                    <div className="text-3xl font-mono font-extrabold text-white tracking-wider animate-pulse">
                      {formatTime(currentTime)}
                    </div>

                    {/* Слайдер громкости минусовки прямо во время записи */}
                    <div className="bg-black/40 p-3 rounded-lg border border-white/[0.05] space-y-1.5 text-left">
                      <div className="flex items-center justify-between text-[11px] text-zinc-400">
                        <span className="font-bold text-white flex items-center gap-1">
                          🎧 Громкость минусовки в ушах:
                        </span>
                        <span className="font-mono text-cyan-400 font-extrabold">{masterVolume}%</span>
                      </div>
                      <input 
                        type="range" 
                        min={0} 
                        max={100} 
                        value={masterVolume} 
                        onChange={(e) => setMasterVolume(parseInt(e.target.value))}
                        className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                      />
                    </div>

                    <p className="text-[10px] text-rose-300 flex items-center justify-center gap-1.5 font-medium bg-rose-500/10 py-1.5 px-2 rounded border border-rose-500/20">
                      <Headphones className="w-3.5 h-3.5 text-rose-400 animate-bounce" />
                      Обязательно используйте наушники, чтобы песня не попадала в микрофон!
                    </p>

                    <button 
                      id="btn-stop-rec"
                      onClick={stopVoiceRecording}
                      className="w-full py-2.5 bg-rose-500 hover:bg-rose-400 text-white font-extrabold text-xs rounded-lg transition-all duration-200 shadow-lg shadow-rose-500/25 hover:scale-[1.02] active:scale-[0.98] cursor-pointer"
                    >
                      Остановить и Сохранить
                    </button>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {!recordedBuffer ? (
                      <div className="text-center p-4 bg-black/40 border border-white/[0.06] rounded-xl space-y-4">
                        <p className="text-xs text-zinc-400 leading-relaxed font-medium">
                          Нажмите кнопку ниже, чтобы запустить проигрывание минусовки и одновременно начать запись вашего пения через микрофон.
                        </p>

                        {/* Инструкции по подавлению эха и наушникам до начала записи */}
                        <div className="p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg text-left space-y-2">
                          <div className="flex items-center gap-1.5 text-[11px] font-bold text-amber-400">
                            <span>⚠️ Предотвращение эха и шума</span>
                          </div>
                          <p className="text-[10px] text-zinc-300 leading-relaxed">
                            Если записывать без наушников, музыка из колонок вернется в микрофон и создаст неприятное двойное эхо. <b>Настоятельно рекомендуем надеть наушники!</b>
                          </p>

                          <div className="pt-1.5 border-t border-white/[0.04] space-y-2">
                            {/* Интеллектуальное эхоподавление в браузере */}
                            <label className="flex items-center gap-2 cursor-pointer select-none">
                              <input 
                                type="checkbox"
                                checked={useEchoCancellation}
                                onChange={(e) => setUseEchoCancellation(e.target.checked)}
                                className="w-3.5 h-3.5 rounded border-white/[0.1] bg-black/40 text-rose-500 focus:ring-0 cursor-pointer accent-rose-500"
                              />
                              <span className="text-[10px] text-zinc-200 font-medium">
                                Встроить фильтр эхоподавления (Echo Cancellation)
                              </span>
                            </label>
                          </div>
                        </div>

                        {/* Регулировка громкости минусовки до начала записи */}
                        <div className="space-y-1.5 text-left pt-1">
                          <div className="flex items-center justify-between text-[11px] text-zinc-400">
                            <span className="font-bold text-white flex items-center gap-1">
                              🎵 Громкость минусовки при записи:
                            </span>
                            <span className="font-mono text-cyan-400 font-extrabold">{masterVolume}%</span>
                          </div>
                          <input 
                            type="range" 
                            min={0} 
                            max={100} 
                            value={masterVolume} 
                            onChange={(e) => setMasterVolume(parseInt(e.target.value))}
                            className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                          />
                        </div>

                        <button 
                          id="btn-start-rec"
                          onClick={startVoiceRecording}
                          className="px-4 py-2.5 bg-rose-500/10 hover:bg-rose-500/20 text-rose-400 border border-rose-500/20 hover:border-rose-500/40 text-xs font-bold rounded-lg transition-all duration-200 flex items-center justify-center gap-2 mx-auto active:scale-[0.98] cursor-pointer w-full"
                        >
                          <Mic className="w-4 h-4 animate-bounce" />
                          Включить микрофон и начать петь
                        </button>
                      </div>
                    ) : (
                      <div className="p-4 bg-black/40 border border-white/[0.06] rounded-xl space-y-4 shadow-inner">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-1.5">
                            <Check className="w-4 h-4 text-emerald-400" />
                            <span className="text-xs font-extrabold text-emerald-400">Голос записан ({formatTime(recordingDuration)})</span>
                          </div>
                          <button 
                            id="btn-delete-voice"
                            onClick={handleDeleteVoice}
                            className="p-1.5 text-zinc-500 hover:text-rose-400 hover:bg-white/[0.04] border border-transparent hover:border-white/[0.08] rounded transition-all duration-150"
                            title="Удалить запись голоса"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>

                        {/* Звуковые настройки записанного вокала */}
                        <div className="space-y-4 pt-2.5 border-t border-white/[0.06]">
                          
                          {/* Громкость голоса */}
                          <div className="space-y-1.5">
                            <div className="flex items-center justify-between text-[11px] text-zinc-400">
                              <span className="font-bold text-white">Громкость вашего голоса:</span>
                              <span className="font-mono text-rose-400 font-extrabold">{voiceVolume}%</span>
                            </div>
                            <div className="flex items-center gap-2">
                              <button 
                                id="btn-toggle-mute-voice"
                                onClick={() => setIsVoiceMuted(!isVoiceMuted)}
                                className={`p-1.5 rounded-md border text-xs transition-all duration-150 ${
                                  isVoiceMuted ? 'bg-rose-500/20 text-rose-400 border-rose-500/30' : 'text-zinc-400 border-white/[0.08] hover:bg-white/[0.05]'
                                }`}
                              >
                                <VolumeX className="w-3.5 h-3.5" />
                              </button>
                              <input 
                                id="slider-voice-vol"
                                type="range" 
                                min={0} 
                                max={150} 
                                value={voiceVolume} 
                                onChange={(e) => setVoiceVolume(parseInt(e.target.value))}
                                className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-rose-400 outline-none hover:bg-white/[0.1] transition-colors"
                              />
                            </div>
                          </div>

                          {/* Сдвиг латентности (выравнивание) */}
                          <div className="space-y-1.5">
                            <div className="flex items-center justify-between text-[11px] text-zinc-400">
                              <span className="font-bold text-white">Задержка голоса (Latency Shift):</span>
                              <span className="font-mono text-cyan-400 font-bold">{voiceLatencyOffset > 0 ? '+' : ''}{voiceLatencyOffset} мс</span>
                            </div>
                            <input 
                              id="slider-voice-latency"
                              type="range" 
                              min={-200} 
                              max={200} 
                              step={5}
                              value={voiceLatencyOffset} 
                              onChange={(e) => setVoiceLatencyOffset(parseInt(e.target.value))}
                              className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-cyan-400 outline-none hover:bg-white/[0.1] transition-colors"
                            />
                            <p className="text-[9px] text-zinc-500 leading-normal">
                              Двигайте ползунок, чтобы идеально сопоставить ваш голос с ритмом песни (помогает при задержках микрофона).
                            </p>
                          </div>

                          {/* Профессиональные Студийные Эффекты */}
                          <div className="space-y-3 pt-3 border-t border-white/[0.06]">
                            <span className="text-[10px] uppercase font-bold tracking-wider text-cyan-400 flex items-center gap-1.5 text-glow-cyan font-mono">
                              <Sparkles className="w-3 h-3 text-cyan-400 animate-pulse" />
                              Профессиональные Студийные Эффекты
                            </span>

                            {/* Реверберация (Space) */}
                            <div className="space-y-1">
                              <div className="flex justify-between text-[11px] text-zinc-400">
                                <span>Реверберация (Студийное пространство)</span>
                                <span className="font-mono text-amber-400 font-bold">{voiceReverb}%</span>
                              </div>
                              <input 
                                id="slider-voice-reverb"
                                type="range" 
                                min={0} 
                                max={100} 
                                value={voiceReverb} 
                                onChange={(e) => setVoiceReverb(parseInt(e.target.value))}
                                className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-amber-400 outline-none hover:bg-white/[0.1] transition-colors"
                              />
                            </div>

                            {/* Эхо / Дилей */}
                            <div className="space-y-1">
                              <div className="flex justify-between text-[11px] text-zinc-400">
                                <span>Дилей (Эхо / Повторения)</span>
                                <span className="font-mono text-amber-400 font-bold">{voiceEcho}%</span>
                              </div>
                              <input 
                                id="slider-voice-echo"
                                type="range" 
                                min={0} 
                                max={100} 
                                value={voiceEcho} 
                                onChange={(e) => setVoiceEcho(parseInt(e.target.value))}
                                className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-amber-400 outline-none hover:bg-white/[0.1] transition-colors"
                              />
                            </div>
                          </div>

                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Регулировка громкости минусовки прямо во время записи */}
                <div className="pt-4 border-t border-white/[0.06] space-y-3 text-left">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-zinc-300 flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5 text-rose-400" />
                      Громкость музыки при записи (плейбек):
                    </span>
                    <span className="text-[9px] bg-rose-500/10 text-rose-400 font-mono px-1.5 py-0.5 rounded border border-rose-500/20 font-bold uppercase animate-pulse">LIVE CONTROL</span>
                  </div>

                  {/* Слайдер общей фонограммы */}
                  <div className="space-y-1 bg-black/20 p-2.5 rounded-xl border border-white/[0.04]">
                    <div className="flex justify-between text-[11px] text-zinc-400 font-mono">
                      <span className="font-semibold text-zinc-300">Общая музыка:</span>
                      <span className="font-extrabold text-rose-400">
                        {Math.round((volBacking + volDrums + volInstruments) / 3)}%
                      </span>
                    </div>
                    <input
                      id="recording-master-backing-vol"
                      type="range"
                      min={0}
                      max={120}
                      value={Math.round((volBacking + volDrums + volInstruments) / 3)}
                      onChange={(e) => {
                        const val = parseInt(e.target.value);
                        setVolBacking(val);
                        setVolDrums(val);
                        setVolInstruments(val);
                      }}
                      className="w-full h-1.5 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-rose-400 outline-none hover:bg-white/[0.1] transition-colors"
                      title="Регулировать все три инструментальные дорожки вместе"
                    />
                  </div>

                  {/* Тонкая настройка по дорожкам во время записи */}
                  <div className="grid grid-cols-3 gap-2 text-center">
                    {/* Слайдер Минусовки */}
                    <div className="bg-black/30 p-2 rounded-lg border border-white/[0.02] space-y-1">
                      <span className="text-[10px] text-zinc-400 font-medium block truncate">Минусовка</span>
                      <input
                        id="recording-backing-vol"
                        type="range"
                        min={0}
                        max={120}
                        value={volBacking}
                        onChange={(e) => setVolBacking(parseInt(e.target.value))}
                        className="w-full h-1 bg-white/[0.06] rounded appearance-none cursor-pointer accent-indigo-400 outline-none"
                      />
                      <span className="text-[10px] font-mono text-indigo-400 font-bold block">{volBacking}%</span>
                    </div>

                    {/* Слайдер Барабанов */}
                    <div className="bg-black/30 p-2 rounded-lg border border-white/[0.02] space-y-1">
                      <span className="text-[10px] text-zinc-400 font-medium block truncate">Ритм</span>
                      <input
                        id="recording-drums-vol"
                        type="range"
                        min={0}
                        max={120}
                        value={volDrums}
                        onChange={(e) => setVolDrums(parseInt(e.target.value))}
                        className="w-full h-1 bg-white/[0.06] rounded appearance-none cursor-pointer accent-emerald-400 outline-none"
                      />
                      <span className="text-[10px] font-mono text-emerald-400 font-bold block">{volDrums}%</span>
                    </div>

                    {/* Слайдер Мелодии */}
                    <div className="bg-black/30 p-2 rounded-lg border border-white/[0.02] space-y-1">
                      <span className="text-[10px] text-zinc-400 font-medium block truncate">Мелодия</span>
                      <input
                        id="recording-inst-vol"
                        type="range"
                        min={0}
                        max={120}
                        value={volInstruments}
                        onChange={(e) => setVolInstruments(parseInt(e.target.value))}
                        className="w-full h-1 bg-white/[0.06] rounded appearance-none cursor-pointer accent-purple-400 outline-none"
                      />
                      <span className="text-[10px] font-mono text-purple-400 font-bold block">{volInstruments}%</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* ТАКТ И РИТМ */}
              <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-4 border-white/[0.08] shadow-black/40 hover:shadow-[0_0_30px_rgba(99,102,241,0.03)] transition-all duration-300">
                <div className="flex items-center gap-2 border-b border-white/[0.06] pb-3">
                  <Gauge className="w-5 h-5 text-indigo-400" />
                  <div>
                    <h3 className="font-extrabold text-white">Такт и Кликер (Метроном)</h3>
                    <p className="text-xs text-zinc-400">Синхронный метроном для тренировки ритма</p>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-black/40 p-3 rounded-xl border border-white/[0.06] text-center shadow-inner">
                    <span className="text-[10px] text-zinc-500 block uppercase font-mono font-bold">BPM песни</span>
                    <span className="text-2xl font-mono font-black text-indigo-400 text-glow-indigo">{detectedBpm || '—'}</span>
                  </div>
                  <div className="bg-black/40 p-3 rounded-xl border border-white/[0.06] text-center flex flex-col justify-between shadow-inner">
                    <span className="text-[10px] text-zinc-500 block uppercase font-mono font-bold">Рабочий темп</span>
                    <div className="flex items-center justify-center gap-1.5 mt-0.5">
                      <button 
                        id="btn-bpm-dec"
                        onClick={() => handleBpmIncrement(-1)} 
                        className="p-1 hover:bg-white/[0.05] border border-transparent hover:border-white/[0.08] rounded transition-colors"
                      >
                        <MinusIcon className="w-3.5 h-3.5 text-zinc-400" />
                      </button>
                      <span className="text-base font-mono font-black text-white">{tapBpm}</span>
                      <button 
                        id="btn-bpm-inc"
                        onClick={() => handleBpmIncrement(1)} 
                        className="p-1 hover:bg-white/[0.05] border border-transparent hover:border-white/[0.08] rounded transition-colors"
                      >
                        <Plus className="w-3.5 h-3.5 text-zinc-400" />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Tap Tempo & Metronome Toggle */}
                <div className="space-y-3">
                  <button 
                    id="btn-tap-tempo"
                    onClick={handleTapTempo}
                    className="w-full py-2.5 bg-indigo-500/10 hover:bg-indigo-500/20 text-indigo-400 border border-indigo-500/20 hover:border-indigo-500/40 text-xs font-bold rounded-lg transition-all duration-200 active:scale-[0.98]"
                  >
                    <Sliders className="w-4 h-4" />
                    Настучать темп вручную (Tap Tempo)
                  </button>

                  <div className="p-3 bg-black/40 border border-white/[0.06] rounded-xl space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-zinc-300 font-bold">Синхронный Метроном:</span>
                      <button 
                        id="btn-toggle-metronome"
                        onClick={() => setIsMetronomeActive(!isMetronomeActive)}
                        className={`px-3 py-1 text-xs font-black rounded-lg transition-all duration-200 ${
                          isMetronomeActive 
                            ? 'bg-gradient-to-tr from-indigo-500 to-violet-600 text-white shadow-md shadow-indigo-500/20 hover:scale-[1.02]' 
                            : 'bg-white/[0.04] text-zinc-400 hover:text-white border border-white/[0.08] hover:bg-white/[0.08]'
                        }`}
                      >
                        {isMetronomeActive ? 'Включен' : 'Выключен'}
                      </button>
                    </div>

                    {isMetronomeActive && (
                      <div className="space-y-1">
                        <div className="flex justify-between text-[10px] text-zinc-500 font-mono">
                          <span>Громкость метронома:</span>
                          <span className="text-indigo-400 font-bold">{metronomeVolume}%</span>
                        </div>
                        <input 
                          id="slider-metronome-vol"
                          type="range" 
                          min={0} 
                          max={100} 
                          value={metronomeVolume} 
                          onChange={(e) => setMetronomeVolume(parseInt(e.target.value))}
                          className="w-full h-1 bg-white/[0.06] rounded-lg appearance-none cursor-pointer accent-indigo-400 outline-none hover:bg-white/[0.1] transition-colors"
                        />
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* ЭКСПОРТ И СВЕДЕНИЕ */}
              <div className="glass-studio-card rounded-2xl p-6 shadow-xl space-y-4 border-white/[0.08] shadow-black/40 hover:shadow-[0_0_30px_rgba(16,185,129,0.03)] transition-all duration-300">
                <div className="flex items-center gap-2 border-b border-white/[0.06] pb-3">
                  <Download className="w-5 h-5 text-emerald-400" />
                  <div>
                    <h3 className="font-extrabold text-white">Экспорт готовой песни</h3>
                    <p className="text-xs text-zinc-400">Сведите вокал с минусовкой</p>
                  </div>
                </div>

                <p className="text-xs text-zinc-400 leading-relaxed">
                  При нажатии кнопки ниже наше приложение автоматически сведёт ваш записанный голос с вашим текущим миксом ползунков сплиттера, применит выбранные эффекты реверберации и эха и экспортирует файл в студийном качестве WAV (16-bit PCM).
                </p>

                <button 
                  id="btn-export-track"
                  onClick={exportMixedTrack}
                  disabled={isExporting}
                  className="w-full py-3 bg-gradient-to-r from-emerald-400 to-teal-500 hover:from-emerald-300 hover:to-teal-400 text-black font-extrabold text-sm rounded-xl transition-all duration-250 shadow-lg shadow-emerald-500/10 hover:shadow-emerald-500/25 active:scale-[0.98] disabled:opacity-50 flex items-center justify-center gap-2 hover:scale-[1.01] cursor-pointer"
                >
                  {isExporting ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin text-black" />
                      Сведение трека...
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 text-black animate-pulse" />
                      Свести и Скачать Готовый Микс (WAV)
                    </>
                  )}
                </button>
              </div>

            </div>

          </div>
        )}

        {/* ИНСТРУКЦИЯ И СПРАВКА */}
        <div id="instructions" className="glass-studio-card border-white/[0.05] rounded-3xl p-8 space-y-5 shadow-2xl shadow-black/50 hover:border-white/[0.1] transition-colors duration-300">
          <h3 className="text-sm font-extrabold text-white flex items-center gap-2 tracking-tight">
            <Info className="w-4 h-4 text-cyan-400" />
            Инструкция по использованию Вокальной Студии
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-zinc-400 leading-relaxed">
            <div className="space-y-1.5">
              <span className="font-extrabold text-white block">1. Импорт и Сплиттер</span>
              <p>Загрузите оригинальный аудиофайл. Программа мгновенно разложит его на 4 дорожки: вокал, бас-бит, минусовка и клавишные. Вы можете заглушать дорожки (Mute) или слушать их отдельно (Solo).</p>
            </div>
            <div className="space-y-1.5">
              <span className="font-extrabold text-white block">2. Запись голоса (Микрофон)</span>
              <p>Наденьте наушники (чтобы музыка из колонок не попадала в микрофон) и нажмите «Включить микрофон и начать». Пойте поверх минусовки. По окончании пения нажмите «Остановить и Сохранить».</p>
            </div>
            <div className="space-y-1.5">
              <span className="font-extrabold text-white block">3. Сведение эффектов и Экспорт</span>
              <p>Настройте баланс вашего голоса и минусовки. Отрегулируйте сдвиг задержки (Latency Shift) для идеального совпадения. Добавьте студийную реверберацию или эхо, после чего скачайте готовый WAV файл!</p>
            </div>
          </div>
        </div>

      </main>

      {/* Подвал */}
      <footer className="border-t border-white/[0.06] bg-black/60 py-6 text-center text-xs text-zinc-500 font-mono">
        <p>© 2026 Audio Separator & Karaoke Studio • 100% Client-Side DSP Engine • Без папок</p>
      </footer>
    </div>
  );
}

