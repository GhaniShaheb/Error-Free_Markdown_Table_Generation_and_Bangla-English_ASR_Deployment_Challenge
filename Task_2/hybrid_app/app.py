import requests
import streamlit as st

st.set_page_config(page_title='Speech desk | BN + EN', page_icon='🎙', layout='centered')
API='http://127.0.0.1:8000'
local=requests.Session()
local.trust_env=False  # loopback only, no outbound proxy
st.caption('TECHNOHAVEN   /   SPEECH RECOGNITION')
st.title('Bangla & English transcription')
st.write('Upload a short recording or record a voice sample. Language detection is restricted to Bangla and English.')
try:
    health=local.get(API+'/health',timeout=3).json()
except (requests.RequestException, ValueError):
    st.error('Start the API on port 8000, then refresh this page.')
    st.stop()
st.caption('Local API online  ·  '+health['model']+'  ·  '+health['device'])
mode=st.radio('Source',['Upload audio','Microphone'],horizontal=True,label_visibility='collapsed')
clip=(st.file_uploader('WAV, MP3 or FLAC · 0.25–60 seconds · up to 20 MiB',
      type=['wav','mp3','flac']) if mode=='Upload audio' else st.audio_input('Record up to 60 seconds'))
if clip:
    st.audio(clip.getvalue(),format=clip.type)
    if clip.size>20*1024**2:
        st.error('The file exceeds 20 MiB.')
        st.stop()
    if st.button('Transcribe',type='primary'):
        st.session_state.pop('result',None)
        try:
            with st.spinner('Transcribing… The first request loads local model weights.'):
                r=local.post(API+'/transcribe',files={'file':(clip.name,clip.getvalue(),clip.type)},timeout=(5,300))
                data=r.json()
                if r.ok:
                    st.session_state.result=(clip.file_id,data)
                else:
                    st.error(str(data.get('detail','Unable to process this file.')))
        except requests.Timeout:
            st.error('Request timed out. Check the model loading in the API terminal.')
        except (requests.RequestException,ValueError):
            st.error('Could not read a response. Check the local API and retry.')
    saved=st.session_state.get('result')
    if saved and saved[0]==clip.file_id:
        result=saved[1]
        with st.container(border=True):
            a,b=st.columns(2)
            a.metric('Detected language',{'bn':'Bangla','en':'English'}[result['language']])
            b.metric('Server latency',f"{result['latency_ms']:,.0f} ms")
            st.subheader('Transcript')
            st.text(result['transcription'])
            st.download_button('Download text',result['transcription'].encode('utf-8'),'transcript.txt','text/plain')
