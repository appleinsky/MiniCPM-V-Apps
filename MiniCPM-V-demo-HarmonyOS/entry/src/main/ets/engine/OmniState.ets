// State machine for OmniEngine (MiniCPM-o 4.5 full-modal inference).
// First client implementation of MiniCPM-o 4.5 omni inference; no
// Android/iOS counterpart yet.
//
// Same string-discriminator style as LlamaState.ets: any component can
// switch on `name`, and the Error state carries an attached message.
//
//   Uninitialized → Initializing → Initialized → LoadingModel → ModelReady
//        ModelReady → Prefilling → Generating → ModelReady (or Error)

export type OmniStateName =
  | 'Uninitialized'
  | 'Initializing'
  | 'Initialized'
  | 'LoadingModel'
  | 'ModelReady'
  | 'Prefilling'
  | 'Generating'
  | 'Error';

export class OmniState {
  readonly name: OmniStateName;
  readonly errorMessage: string | null;

  private constructor(name: OmniStateName, errorMessage: string | null = null) {
    this.name = name;
    this.errorMessage = errorMessage;
  }

  static readonly Uninitialized = new OmniState('Uninitialized');
  static readonly Initializing  = new OmniState('Initializing');
  static readonly Initialized   = new OmniState('Initialized');
  static readonly LoadingModel  = new OmniState('LoadingModel');
  static readonly ModelReady    = new OmniState('ModelReady');
  static readonly Prefilling    = new OmniState('Prefilling');
  static readonly Generating    = new OmniState('Generating');

  static error(message: string): OmniState {
    return new OmniState('Error', message);
  }
}
